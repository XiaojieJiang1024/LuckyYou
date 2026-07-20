"""聊天规划、动作执行、排盘后检索、审阅与最终回答流程。"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from datetime import datetime
from typing import Any

from backend.app.service.core.agents.openai_chat import OpenAIChat

try:
    from backend.app.utils import logger
except ImportError:  # pragma: no cover
    import logging

    logger = logging.getLogger(__name__)

from prompts import build_final_prompt, build_plan_prompt, build_reflection_prompt
from schemas import Action, ActionResult
from tool_service import convert_chart, rag_look, LiuNianResult

ActionHandler = Callable[[Any], Any]
ACTION_HANDLERS: dict[str, ActionHandler] = {
    "本地文档搜索": rag_look,
    "自动排盘": convert_chart,
}

_GANZHI_RE = re.compile(r"[甲乙丙丁戊己庚辛壬癸][子丑寅卯辰巳午未申酉戌亥]")
_DAY_KEYS = {
    "日柱",
    "日干支",
    "日元干支",
    "daypillar",
    "day_pillar",
    "dayganzhi",
    "day_ganzhi",
}
_HOUR_KEYS = {
    "时柱",
    "時柱",
    "时干支",
    "時干支",
    "hourpillar",
    "hour_pillar",
    "hourganzhi",
    "hour_ganzhi",
}
_FOUR_PILLAR_KEYS = {
    "八字",
    "四柱",
    "原局四柱",
    "命盘四柱",
    "bazi",
    "fourpillars",
    "four_pillars",
    "pillars",
}


def middle_json_model(prompt: str) -> str:
    """兼容旧调用：执行一次普通文本补全。"""
    return OpenAIChat().chat(prompt)


def _strip_code_fence(value: str) -> str:
    text = value.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _parse_json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        raise TypeError(f"期望 JSON 字符串或字典，实际为 {type(value).__name__}")
    parsed = json.loads(_strip_code_fence(value))
    if not isinstance(parsed, dict):
        raise TypeError("规划结果顶层必须为 JSON 对象")
    return parsed


def _normalize_prompt_value(value: Any) -> str:
    """规划器可返回字符串或参数对象；统一编码成 Action.prompt。"""
    if isinstance(value, Mapping):
        return json.dumps(dict(value), ensure_ascii=False, default=str)
    return str(value).strip()


def agent_plan(query: str) -> list[dict[str, Any]]:
    """生成旧版结构的动作计划：每个动作包含 prompts 列表。"""
    if not query or not query.strip():
        return []

    client = OpenAIChat(model=None)
    try:
        data = client.chat_json(
            build_plan_prompt(query),
            response_format={"type": "json_object"},
        )
    except Exception:
        logger.exception("动作规划失败")
        return []

    actions = data.get("actions", [])
    if not isinstance(actions, list):
        logger.warning("动作规划格式错误：actions 不是列表")
        return []

    normalized: list[dict[str, Any]] = []
    for item in actions:
        if not isinstance(item, Mapping):
            continue
        action_name = str(item.get("action_name", "")).strip()
        prompts = item.get("prompts", [])
        if isinstance(prompts, (str, Mapping)):
            prompts = [prompts]
        if action_name not in ACTION_HANDLERS or not isinstance(prompts, list):
            continue
        clean_prompts: list[str] = []
        for prompt in prompts:
            prompt_text = _normalize_prompt_value(prompt)
            if prompt_text:
                clean_prompts.append(prompt_text)
        if clean_prompts:
            normalized.append({"action_name": action_name, "prompts": clean_prompts})
    return normalized


def adjust_format(original_data: Any) -> list[dict[str, str]]:
    """把 action_name + prompts 展开为 action_name + prompt。"""
    if not original_data:
        return []

    if isinstance(original_data, str):
        original_data = _parse_json_object(original_data).get("actions", [])
    if isinstance(original_data, Mapping):
        original_data = original_data.get("actions", [])
    if not isinstance(original_data, Iterable):
        raise TypeError("original_data 必须为可迭代动作集合")

    adjusted: list[dict[str, str]] = []
    for item in original_data:
        if isinstance(item, Action):
            adjusted.append(item.to_dict())
            continue
        if not isinstance(item, Mapping):
            continue

        action_name = str(item.get("action_name", "")).strip()
        if not action_name:
            continue

        if "prompt" in item:
            prompts = [item.get("prompt")]
        else:
            prompts = item.get("prompts", [])
            if isinstance(prompts, (str, Mapping)):
                prompts = [prompts]

        for prompt in prompts or []:
            prompt_text = _normalize_prompt_value(prompt)
            if prompt_text:
                adjusted.append({"action_name": action_name, "prompt": prompt_text})
    return adjusted


def deduplicate_memory_global(memory: Any) -> Any:
    """按 content_with_weight 原文全局去重，不使用可能碰撞的内置 hash。"""
    if not isinstance(memory, list):
        return memory

    seen_content: set[str] = set()
    deduplicated_memory: list[Any] = []

    for memory_item in memory:
        if not isinstance(memory_item, Mapping) or "结果" not in memory_item:
            deduplicated_memory.append(memory_item)
            continue

        result = memory_item["结果"]
        if not isinstance(result, list):
            deduplicated_memory.append(dict(memory_item))
            continue

        deduplicated_result: list[Any] = []
        for item in result:
            if not isinstance(item, Mapping) or "content_with_weight" not in item:
                deduplicated_result.append(item)
                continue

            content = str(item.get("content_with_weight", "")).strip()
            if not content or content not in seen_content:
                if content:
                    seen_content.add(content)
                deduplicated_result.append(dict(item))

        new_memory_item = dict(memory_item)
        new_memory_item["结果"] = deduplicated_result
        deduplicated_memory.append(new_memory_item)

    return deduplicated_memory


def process_actions(
        actions: Iterable[Action | Mapping[str, Any]],
        *,
        handlers: Mapping[str, ActionHandler] | None = None,
) -> list[dict[str, Any]]:
    """顺序执行动作；单个动作失败不会中断整个流程。"""
    registry = dict(handlers or ACTION_HANDLERS)
    results: list[ActionResult] = []

    for raw_action in actions:
        try:
            action = raw_action if isinstance(raw_action, Action) else Action.from_mapping(raw_action)
        except (TypeError, ValueError) as exc:
            logger.warning("跳过无效动作：%s", exc)
            continue

        handler = registry.get(action.action_name)
        if handler is None:
            results.append(
                ActionResult(
                    action_name=action.action_name,
                    prompt=action.prompt,
                    success=False,
                    error=f"未知的动作类型：{action.action_name}",
                )
            )
            continue

        try:
            # rag_look 现已支持单个结构化 prompt；不会再出现缺少 question 参数。
            result = handler(action.prompt)
            results.append(
                ActionResult(
                    action_name=action.action_name,
                    prompt=action.prompt,
                    result=result,
                )
            )
        except Exception as exc:
            logger.exception("动作执行失败：%s", action.action_name)
            results.append(
                ActionResult(
                    action_name=action.action_name,
                    prompt=action.prompt,
                    success=False,
                    error=str(exc),
                )
            )

    return deduplicate_memory_global([item.to_memory_item() for item in results])


def _decode_json_recursively(value: Any) -> Any:
    if isinstance(value, str):
        text = value.strip()
        if text and text[0] in "[{":
            try:
                return _decode_json_recursively(json.loads(text))
            except json.JSONDecodeError:
                return value
        return value
    if isinstance(value, Mapping):
        return {str(k): _decode_json_recursively(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_json_recursively(v) for v in value]
    return value


def _normalize_key(key: Any) -> str:
    return str(key).strip().replace(" ", "").lower()


def _first_ganzhi(value: Any) -> str | None:
    if isinstance(value, str):
        match = _GANZHI_RE.search(value)
        return match.group(0) if match else None
    if isinstance(value, Mapping):
        # 常见结构：{"天干": "甲", "地支": "子"}
        stem = value.get("天干") or value.get("stem") or value.get("gan")
        branch = value.get("地支") or value.get("branch") or value.get("zhi")
        candidate = f"{stem or ''}{branch or ''}"
        match = _GANZHI_RE.search(candidate)
        if match:
            return match.group(0)
        for nested in value.values():
            found = _first_ganzhi(nested)
            if found:
                return found
    if isinstance(value, list):
        for nested in value:
            found = _first_ganzhi(nested)
            if found:
                return found
    return None


def _find_named_pillar(value: Any, target_keys: set[str]) -> str | None:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if _normalize_key(key) in target_keys:
                found = _first_ganzhi(nested)
                if found:
                    return found
        for nested in value.values():
            found = _find_named_pillar(nested, target_keys)
            if found:
                return found
    elif isinstance(value, list):
        for nested in value:
            found = _find_named_pillar(nested, target_keys)
            if found:
                return found
    return None


def _tokens_from_four_pillars(value: Any) -> list[str]:
    if isinstance(value, str):
        return _GANZHI_RE.findall(value)
    if isinstance(value, list):
        tokens: list[str] = []
        for item in value:
            found = _first_ganzhi(item)
            if found:
                tokens.append(found)
        return tokens
    if isinstance(value, Mapping):
        day = _find_named_pillar(value, _DAY_KEYS)
        hour = _find_named_pillar(value, _HOUR_KEYS)
        if day and hour:
            # 前两项不重要，只保证调用方可取索引 2、3。
            return ["", "", day, hour]
        tokens: list[str] = []
        for item in value.values():
            found = _first_ganzhi(item)
            if found:
                tokens.append(found)
        return tokens
    return []


def _find_four_pillars(value: Any) -> tuple[str | None, str | None]:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if _normalize_key(key) in _FOUR_PILLAR_KEYS:
                tokens = _tokens_from_four_pillars(nested)
                if len(tokens) >= 4 and tokens[2] and tokens[3]:
                    return tokens[2], tokens[3]
        for nested in value.values():
            day, hour = _find_four_pillars(nested)
            if day and hour:
                return day, hour
    elif isinstance(value, list):
        for nested in value:
            day, hour = _find_four_pillars(nested)
            if day and hour:
                return day, hour
    return None, None


def _extract_day_hour_pillars(value: Any) -> tuple[str | None, str | None]:
    """从未知 BaziResult 结构中尽量稳健地提取日柱和时柱。"""
    decoded = _decode_json_recursively(value)
    day = _find_named_pillar(decoded, _DAY_KEYS)
    hour = _find_named_pillar(decoded, _HOUR_KEYS)
    if day and hour:
        return day, hour

    four_day, four_hour = _find_four_pillars(decoded)
    day = day or four_day
    hour = hour or four_hour
    if day and hour:
        return day, hour

    # 最后兼容文本格式，如“日柱：丙辰，时柱：庚寅”。
    text = json.dumps(decoded, ensure_ascii=False, default=str)
    if not day:
        match = re.search(
            r"(?:日柱|日干支)[^甲乙丙丁戊己庚辛壬癸]{0,20}([甲乙丙丁戊己庚辛壬癸][子丑寅卯辰巳午未申酉戌亥])", text)
        day = match.group(1) if match else None
    if not hour:
        match = re.search(
            r"(?:时柱|時柱|时干支|時干支)[^甲乙丙丁戊己庚辛壬癸]{0,20}([甲乙丙丁戊己庚辛壬癸][子丑寅卯辰巳午未申酉戌亥])",
            text)
        hour = match.group(1) if match else None
    return day, hour


def _iter_bazi_results(memory: list[dict[str, Any]]) -> Iterator[Any]:
    for item in memory:
        if not isinstance(item, Mapping) or item.get("动作") != "自动排盘":
            continue
        result = _decode_json_recursively(item.get("结果"))
        if isinstance(result, Mapping):
            tool_results = result.get("tool_results", [])
            if isinstance(tool_results, list):
                for execution in tool_results:
                    if not isinstance(execution, Mapping):
                        continue
                    if str(execution.get("name", "")) == "BaziResult" and not execution.get("error"):
                        yield execution.get("result")


def _existing_rag_requests(memory: list[dict[str, Any]]) -> set[tuple[str, str]]:
    existing: set[tuple[str, str]] = set()
    for item in memory:
        if not isinstance(item, Mapping) or item.get("动作") != "本地文档搜索":
            continue
        prompt = item.get("提问")
        try:
            parsed = json.loads(str(prompt))
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(parsed, Mapping):
            index_name = str(parsed.get("indexNames", "")).strip()
            question = str(parsed.get("question", "")).strip()
            if index_name and question:
                existing.add((index_name, question))
    return existing


def enrich_memory_with_chart_rag(
        memory: list[dict[str, Any]],
        *,
        rag_handler: ActionHandler = rag_look,
) -> list[dict[str, Any]]:
    """排盘完成后按日柱、时柱强制补做 RAG，解决一次性规划的依赖问题。"""
    enriched = list(memory)
    existing = _existing_rag_requests(enriched)
    found_bazi_result = False
    extracted_any = False

    for bazi_result in _iter_bazi_results(enriched):
        found_bazi_result = True
        day_pillar, hour_pillar = _extract_day_hour_pillars(bazi_result)
        if not day_pillar or not hour_pillar:
            continue
        extracted_any = True

        requests = [
            {
                "indexNames": "三命通会的结果",
                "question": f"{day_pillar}日{hour_pillar}时",
            },
            {
                "indexNames": "三滴天髓的结果",
                "question": f"{day_pillar}、{hour_pillar}",
            },
        ]
        for request in requests:
            signature = (request["indexNames"], request["question"])
            if signature in existing:
                continue
            prompt = json.dumps(request, ensure_ascii=False)
            try:
                result = rag_handler(request)
                enriched.append(
                    ActionResult(
                        action_name="本地文档搜索",
                        prompt=prompt,
                        result=result,
                    ).to_memory_item()
                )
            except Exception as exc:
                logger.exception("排盘后自动 RAG 失败：%s", request)
                enriched.append(
                    ActionResult(
                        action_name="本地文档搜索",
                        prompt=prompt,
                        success=False,
                        error=str(exc),
                    ).to_memory_item()
                )
            existing.add(signature)

    if found_bazi_result and not extracted_any:
        enriched.append(
            ActionResult(
                action_name="自动古籍检索",
                prompt="从 BaziResult 提取日柱和时柱",
                result=[],
                success=False,
                error="BaziResult 已返回，但未识别到日柱和时柱字段；请核对工具返回字段名。",
            ).to_memory_item()
        )

    return deduplicate_memory_global(enriched)


def reflection(user_query: str, memory_global: list[dict[str, Any]]) -> str:
    """只做一次结果审阅，不重复执行动作。"""
    if not memory_global:
        return "当前没有可审阅的工具结果，应优先说明缺少信息或动作规划失败。"
    return OpenAIChat().chat(build_reflection_prompt(user_query, memory_global))


def _sse_event(event: str, payload: Mapping[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False, default=str)
    return f"event: {event}\ndata: {data}\n\n"


def _iter_completion(client: OpenAIChat, prompt: str) -> Iterator[str]:
    try:
        stream = client.stream_chat(prompt)
        yielded = False
        for chunk in stream:
            if chunk:
                yielded = True
                yield chunk
        if yielded:
            return
    except Exception:
        logger.exception("流式输出失败，回退为非流式补全")

    content = client.chat(prompt)
    if content:
        yield content

def enrich_memory_with_liunian(
    memory: list[dict[str, Any]],
    start_year: int | None = None,
    end_year: int | None = None,
) -> list[dict[str, Any]]:
    """BaziResult 执行成功后，强制补充具体流年干支。"""

    enriched = list(memory)

    # 只有成功执行过自动排盘，才调用流年工具
    has_bazi_result = any(
        isinstance(item, Mapping)
        and item.get("动作") == "自动排盘"
        and item.get("成功", True)
        for item in memory
    )

    if not has_bazi_result:
        return enriched

    current_year = datetime.now().year
    start_year = start_year or current_year
    end_year = end_year or current_year + 10

    try:
        result = LiuNianResult(start_year, end_year)

        enriched.append(
            ActionResult(
                action_name="具体流年",
                prompt=json.dumps(
                    {
                        "start_year": start_year,
                        "end_year": end_year,
                    },
                    ensure_ascii=False,
                ),
                result=result,
            ).to_memory_item()
        )
    except Exception as exc:
        logger.exception("流年工具调用失败")

        enriched.append(
            ActionResult(
                action_name="具体流年",
                prompt=f"{start_year}-{end_year}",
                success=False,
                error=str(exc),
            ).to_memory_item()
        )

    return enriched
def final_answer(user_query: str) -> Generator[str, None, None]:
    """执行完整流程并返回 SSE 字符串生成器。"""
    planned = agent_plan(user_query)
    actions = adjust_format(planned)
    for action in actions:
        yield _sse_event(
            "message",
            {
                "role": "agent",
                "stage": "action_started",
                "action_name": action["action_name"],
                "content": f'正在执行{action["action_name"]}: "{action["prompt"]}"',
            },
        )
    memory = process_actions(actions)
    memory = enrich_memory_with_liunian(memory)
    before_enrich = len(memory)
    memory = enrich_memory_with_chart_rag(memory)
    added_items = memory[before_enrich:]
    if any(
            item.get("动作") == "本地文档搜索" and item.get("成功", False)
            for item in added_items
            if isinstance(item, Mapping)
    ):
        yield _sse_event(
            "message",
            {
                "role": "agent",
                "stage": "rag_enriched",
                "content": "已根据 BaziResult 返回的日柱、时柱补充本地古籍检索。",
            },
        )

    failed_count = sum(
        1
        for item in memory
        if isinstance(item, Mapping) and not item.get("成功", True)
    )
    completion_text = (
        "工具调用与资料检索已完成。"
        if failed_count == 0
        else f"工具流程已结束，其中 {failed_count} 项失败；失败原因已写入结果。"
    )
    yield _sse_event(
        "message",
        {
            "role": "agent",
            "stage": "actions_completed",
            "content": completion_text,
            "result_count": len(memory),
            "failure_count": failed_count,
        },
    )
    review = reflection(user_query, memory)
    final_prompt = build_final_prompt(user_query, memory, review)
    client = OpenAIChat()
    for chunk in _iter_completion(client, final_prompt):
        yield _sse_event(
            "message",
            {
                "role": "assistant",
                "stage": "answer",
                "content": chunk,
            },
        )

    yield _sse_event("done", {"status": "completed"})


def total_analysis(question: str) -> str:
    """非 SSE 调用入口，直接返回完整最终文本。"""
    planned = agent_plan(question)
    actions = adjust_format(planned)
    memory = process_actions(actions)
    memory = enrich_memory_with_liunian(memory)
    memory = enrich_memory_with_chart_rag(memory)
    review = reflection(question, memory)
    prompt = build_final_prompt(question, memory, review)
    return OpenAIChat().chat(prompt)


if __name__ == "__main__":
    res = total_analysis("男，1983-04-01 22:00:00")
    print(res)
