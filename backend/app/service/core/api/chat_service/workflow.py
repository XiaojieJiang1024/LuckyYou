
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

try:
    from .prompts import (
        build_draft_prompt,
        build_final_prompt,
        build_followup_draft_prompt,
        build_followup_final_prompt,
        build_followup_reflection_prompt,
        build_general_chat_prompt,
        build_plan_prompt,
        build_reflection_prompt,
        get_ditian_sui_excerpt,
    )
    from .relation_checker import build_relation_evidence, render_relation_evidence
    from .schemas import Action, ActionResult
    from .session_service import load_chart_context, load_recent_chats, persist_chat_record
    from .tool_service import LiuNianResult, convert_chart, rag_look
except ImportError:  # 兼容直接运行当前目录脚本
    from prompts import (
        build_draft_prompt,
        build_final_prompt,
        build_followup_draft_prompt,
        build_followup_final_prompt,
        build_followup_reflection_prompt,
        build_general_chat_prompt,
        build_plan_prompt,
        build_reflection_prompt,
        get_ditian_sui_excerpt,
    )
    from relation_checker import build_relation_evidence, render_relation_evidence
    from schemas import Action, ActionResult
    from session_service import load_chart_context, load_recent_chats, persist_chat_record
    from tool_service import LiuNianResult, convert_chart, rag_look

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

_BIRTH_DATE_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}[-/.年](?:0?[1-9]|1[0-2])[-/.月](?:0?[1-9]|[12]\d|3[01])日?(?!\d)")
_BIRTH_TIME_RE = re.compile(r"(?<!\d)(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?!\d)")
_NEW_CHART_KEYWORDS = (
    "重新排盘",
    "重新算",
    "重排",
    "换一个人",
    "另一个人",
    "另一位",
    "新的命盘",
    "新命盘",
)
_CHART_REQUEST_KEYWORDS = (
    "排盘",
    "八字",
    "命盘",
    "看命",
    "生辰",
)
_PERSONAL_TOPIC_KEYWORDS = (
    "感情",
    "婚姻",
    "姻缘",
    "配偶",
    "另一半",
    "桃花",
    "事业",
    "工作",
    "财运",
    "财富",
    "健康",
    "子女",
    "父母",
    "学业",
    "性格",
    "大运",
    "流年",
    "哪一年",
    "晚年",
)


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


def _memory_has_bazi_result(memory: Any) -> bool:
    """判断 memory 是否包含一次成功的 BaziResult 调用。"""
    if not isinstance(memory, list):
        return False
    for item in memory:
        if not isinstance(item, Mapping):
            continue
        if item.get("动作") != "自动排盘" or not item.get("成功", True):
            continue
        result = _decode_json_recursively(item.get("结果"))
        if not isinstance(result, Mapping):
            continue
        tool_results = result.get("tool_results")
        if not isinstance(tool_results, list):
            continue
        if any(
            isinstance(tool_result, Mapping)
            and str(tool_result.get("name", "")) == "BaziResult"
            and not tool_result.get("error")
            and tool_result.get("result") is not None
            for tool_result in tool_results
        ):
            return True
    return False


def _looks_like_complete_birth_input(query: str) -> bool:
    normalized = query.strip()
    return bool(
        ("男" in normalized or "女" in normalized)
        and _BIRTH_DATE_RE.search(normalized)
        and _BIRTH_TIME_RE.search(normalized)
    )


def _looks_like_new_chart_request(query: str) -> bool:
    normalized = query.strip()
    return _looks_like_complete_birth_input(normalized) or any(
        keyword in normalized for keyword in _NEW_CHART_KEYWORDS
    )


def _looks_like_personal_topic(query: str) -> bool:
    normalized = query.strip()
    return any(keyword in normalized for keyword in _PERSONAL_TOPIC_KEYWORDS)


def detect_conversation_mode(
    user_query: str,
    chart_memory: list[dict[str, Any]] | None,
) -> str:
    """返回 initial、followup、missing_chart 或 general。

    只要当前 session 有有效命盘，普通追问默认复用命盘；只有用户明确提供一套新的
    完整出生信息或要求重排时，才回到首次排盘流程。
    """
    has_chart = _memory_has_bazi_result(chart_memory or [])
    if has_chart and not _looks_like_new_chart_request(user_query):
        return "followup"
    if (
        _looks_like_new_chart_request(user_query)
        or _BIRTH_DATE_RE.search(user_query)
        or any(keyword in user_query for keyword in _CHART_REQUEST_KEYWORDS)
    ):
        return "initial"
    if _looks_like_personal_topic(user_query):
        return "missing_chart"
    return "general"


def _truncate_value(value: Any, *, max_text: int = 2400, max_items: int = 4) -> Any:
    """压缩追问提示词中的 RAG 文本，保留结构化命盘数据。"""
    if isinstance(value, str):
        return value if len(value) <= max_text else value[:max_text] + "…"
    if isinstance(value, list):
        return [
            _truncate_value(item, max_text=max_text, max_items=max_items)
            for item in value[:max_items]
        ]
    if isinstance(value, Mapping):
        return {
            str(key): _truncate_value(nested, max_text=max_text, max_items=max_items)
            for key, nested in value.items()
        }
    return value


def compact_chart_memory(memory: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """为专题追问保留必要上下文，避免把旧回答和大量 RAG 全量塞入提示词。"""
    compacted: list[dict[str, Any]] = []
    for item in memory:
        if not isinstance(item, Mapping):
            continue
        action_name = str(item.get("动作", ""))
        if action_name == "组合集全核验":
            # 每轮都会根据当前 memory 重新计算，不复用旧核验对象。
            continue
        if action_name == "本地文档搜索":
            compacted.append(_truncate_value(dict(item), max_text=1800, max_items=3))
        elif action_name in {"自动排盘", "具体流年", "自动古籍检索"}:
            compacted.append(dict(item))
    return deduplicate_memory_global(compacted)


def _requested_year_range(user_query: str) -> tuple[int, int] | None:
    years = sorted({int(value) for value in re.findall(r"(?<!\d)((?:19|20|21)\d{2})(?!\d)", user_query)})
    if not years:
        return None
    return years[0], years[-1]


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
                "indexNames": "滴天髓的结果",
                "question": f"{day_pillar[0]}日主 {day_pillar}日 {hour_pillar}时",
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


def reflection(
        user_query: str,
        memory_global: list[dict[str, Any]],
        draft: str,
        relation_evidence: Mapping[str, Any],
) -> str:
    """审阅已经生成的草稿，而不是在草稿生成前预审材料。"""
    if not memory_global:
        return "当前没有可审阅的工具结果，应优先说明缺少信息或动作规划失败。"
    result = OpenAIChat().chat(
        build_reflection_prompt(
            user_query,
            memory_global,
            draft,
            relation_evidence,
        )
    )
    return str(result or "").strip()


def _required_content_issues(
        answer: str,
        relation_evidence: Mapping[str, Any],
) -> list[str]:
    """检查最终文本是否至少包含两个不可省略的分析区块。"""
    issues: list[str] = []
    if "组合集全核验" not in answer:
        issues.append("缺少‘组合集全核验’小节")
    if "滴天髓分析参考" not in answer:
        issues.append("缺少‘滴天髓分析参考’小节")

    ditian_excerpt = get_ditian_sui_excerpt(relation_evidence)
    reference_text = ditian_excerpt.split("固定参考条文：", 1)[-1]
    if reference_text and reference_text[:8] not in answer:
        issues.append("未实际引用与日主对应的固定《滴天髓》条文")

    for row in relation_evidence.get("years") or []:
        year_text = f"{row.get('year')}年"
        if year_text not in answer:
            issues.append(f"组合核验遗漏 {year_text}")
    return issues


def _ensure_required_appendices(
        answer: str,
        relation_evidence: Mapping[str, Any],
) -> str:
    """模型二次修复后仍遗漏时，以程序内容兜底，避免规则再次被忽略。"""
    result = answer.strip()
    if "组合集全核验" not in result:
        result = f"{result}\n\n{render_relation_evidence(relation_evidence)}".strip()

    if "滴天髓分析参考" not in result:
        excerpt = get_ditian_sui_excerpt(relation_evidence)
        result = (
            f"{result}\n\n## 滴天髓分析参考\n"
            f"- {excerpt}\n"
            "- 该条为固定分析参考；具体是否适用，仍以原局、大运和流年工具数据为准。"
        ).strip()
    return result


def _generate_checked_answer(
        user_query: str,
        memory: list[dict[str, Any]],
        relation_evidence: Mapping[str, Any],
) -> str:
    """草稿 -> 审阅草稿 -> 修复 -> 必填项二次校验。"""
    client = OpenAIChat()

    draft_raw = client.chat(
        build_draft_prompt(user_query, memory, relation_evidence)
    )
    draft = str(draft_raw or "").strip()

    review = reflection(user_query, memory, draft, relation_evidence)
    final_raw = client.chat(
        build_final_prompt(
            user_query,
            memory,
            draft,
            review,
            relation_evidence,
        )
    )
    final_text = str(final_raw or "").strip()

    issues = _required_content_issues(final_text, relation_evidence)
    if issues:
        second_review = "二次硬校验发现：" + "；".join(issues) + "。必须全部修复。"
        repaired_raw = client.chat(
            build_final_prompt(
                user_query,
                memory,
                final_text,
                second_review,
                relation_evidence,
            )
        )
        final_text = str(repaired_raw or final_text).strip()

    return _ensure_required_appendices(final_text, relation_evidence)


def _generate_followup_answer(
    user_query: str,
    chart_memory: list[dict[str, Any]],
    recent_dialogue: list[dict[str, Any]],
    relation_evidence: Mapping[str, Any],
) -> str:
    """使用独立专题模板回答追问，不触发首次排盘报告结构。"""
    client = OpenAIChat()
    prompt_memory = compact_chart_memory(chart_memory)
    draft_raw = client.chat(
        build_followup_draft_prompt(
            user_query,
            prompt_memory,
            recent_dialogue,
            relation_evidence,
        )
    )
    draft = str(draft_raw or "").strip()

    review_raw = client.chat(
        build_followup_reflection_prompt(
            user_query,
            prompt_memory,
            draft,
            relation_evidence,
        )
    )
    review = str(review_raw or "").strip()

    final_raw = client.chat(
        build_followup_final_prompt(
            user_query,
            prompt_memory,
            recent_dialogue,
            draft,
            review,
            relation_evidence,
        )
    )
    final_text = str(final_raw or draft).strip()

    # 追问场景的最后一道程序防线：模型不得退回“本轮未提供出生信息”的模板。
    forbidden_markers = (
        "未取得排盘数据",
        "未能获取命主性别",
        "请提供准确的出生年",
        "BaziResult 缺失",
        "BaziResult缺失",
    )
    if any(marker in final_text for marker in forbidden_markers):
        repair_instruction = (
            "当前会话已有有效 BaziResult。删除所有‘数据缺失/重新提供出生信息’内容，"
            "只基于已提供命盘直接回答本轮专题问题。"
        )
        repaired_raw = client.chat(
            build_followup_final_prompt(
                user_query,
                prompt_memory,
                recent_dialogue,
                final_text,
                repair_instruction,
                relation_evidence,
            )
        )
        final_text = str(repaired_raw or final_text).strip()
    return final_text


def _generate_general_answer(
    user_query: str,
    recent_dialogue: list[dict[str, Any]],
) -> str:
    result = OpenAIChat().chat(build_general_chat_prompt(user_query, recent_dialogue))
    return str(result or "").strip()


def _missing_chart_answer() -> str:
    return (
        "可以分析，但当前会话里还没有可复用的命盘。请发送：性别、公历出生日期、"
        "出生时间，例如“男，1962-06-27 04:30:00”。"
    )


def _prepare_followup_context(
    user_query: str,
    saved_memory: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    # 持久化时保留完整工具上下文；只在构造模型提示词时做压缩，避免多轮追问
    # 逐步把原始 RAG 内容截短。
    memory = [
        dict(item)
        for item in saved_memory
        if isinstance(item, Mapping) and item.get("动作") != "组合集全核验"
    ]
    requested_range = _requested_year_range(user_query)
    if requested_range:
        memory = enrich_memory_with_liunian(
            memory,
            start_year=requested_range[0],
            end_year=requested_range[1],
        )
    relation_evidence = build_relation_evidence(memory)
    return memory, relation_evidence


def _extract_chart_agent_answer(memory: list[dict[str, Any]]) -> str | None:
    """排盘工具未成功时，优先返回排盘 Agent 对缺失字段的简短说明。"""
    for item in memory:
        if not isinstance(item, Mapping) or item.get("动作") != "自动排盘":
            continue
        result = _decode_json_recursively(item.get("结果"))
        if not isinstance(result, Mapping):
            continue
        answer = str(result.get("answer", "")).strip()
        if answer:
            return answer
        error = str(item.get("错误", "")).strip()
        if error:
            return f"排盘未完成：{error}"
    return None


def _iter_text_chunks(text: str, chunk_size: int = 800) -> Iterator[str]:
    """对已完成并校验的最终文本分块发送，避免边生成边输出未经审阅的内容。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    for start in range(0, len(text), chunk_size):
        yield text[start:start + chunk_size]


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

    existing_years: set[int] = set()
    for item in enriched:
        if not isinstance(item, Mapping) or item.get("动作") != "具体流年":
            continue
        result = _decode_json_recursively(item.get("结果"))
        if not isinstance(result, list):
            continue
        for row in result:
            if not isinstance(row, Mapping):
                continue
            try:
                existing_years.add(int(row.get("year")))
            except (TypeError, ValueError):
                continue

    current_year = datetime.now().year
    start_year = start_year or current_year
    end_year = end_year or current_year + 10
    if start_year > end_year:
        start_year, end_year = end_year, start_year

    missing_years = [
        year for year in range(start_year, end_year + 1)
        if year not in existing_years
    ]
    if not missing_years:
        return enriched

    try:
        result = [
            row
            for row in LiuNianResult(missing_years[0], missing_years[-1])
            if row.get("year") in set(missing_years)
        ]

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


def final_answer(
    user_query: str,
    session_id: str | None = None,
    user_id: str | None = None,
) -> Generator[str, None, None]:
    """执行会话感知的聊天流程并返回 SSE 字符串生成器。"""
    saved_chart_memory = load_chart_context(session_id)
    recent_dialogue = load_recent_chats(session_id, limit=6)
    mode = detect_conversation_mode(user_query, saved_chart_memory)
    memory: list[dict[str, Any]] = []

    if mode == "followup":
        yield _sse_event(
            "message",
            {
                "role": "agent",
                "stage": "context_reused",
                "content": "已读取当前会话命盘，正在针对本次追问继续分析。",
            },
        )
        memory, relation_evidence = _prepare_followup_context(
            user_query,
            saved_chart_memory,
        )
        final_text = _generate_followup_answer(
            user_query,
            memory,
            recent_dialogue,
            relation_evidence,
        )
        memory.append(
            ActionResult(
                action_name="组合集全核验",
                prompt="复用会话命盘 + 本轮涉及流年",
                result=relation_evidence,
                success=not bool(relation_evidence.get("errors")),
                error="；".join(relation_evidence.get("errors") or []) or None,
            ).to_memory_item()
        )

    elif mode == "missing_chart":
        final_text = _missing_chart_answer()

    elif mode == "general":
        final_text = _generate_general_answer(user_query, recent_dialogue)

    else:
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
        if _memory_has_bazi_result(memory):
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

            relation_evidence = build_relation_evidence(memory)
            memory.append(
                ActionResult(
                    action_name="组合集全核验",
                    prompt="原局 + 当年大运 + 当年流年",
                    result=relation_evidence,
                    success=not bool(relation_evidence.get("errors")),
                    error="；".join(relation_evidence.get("errors") or []) or None,
                ).to_memory_item()
            )
            final_text = _generate_checked_answer(
                user_query,
                memory,
                relation_evidence,
            )
        else:
            # 缺少字段或排盘工具失败时，直接使用 Agent 的简短说明，避免生成
            # “完整但全是数据缺失”的首次报告模板。
            final_text = (
                _extract_chart_agent_answer(memory)
                or "排盘未完成。请确认已提供性别、公历出生日期和出生时间。"
            )

    try:
        for chunk in _iter_text_chunks(final_text):
            yield _sse_event(
                "message",
                {
                    "role": "assistant",
                    "stage": "answer",
                    "content": chunk,
                },
            )
    finally:
        persist_chat_record(
            session_id,
            user_id,
            user_query,
            final_text,
            retrieval_content=memory,
        )

    yield _sse_event("done", {"status": "completed", "mode": mode})


def total_analysis(
    question: str,
    session_id: str | None = None,
    user_id: str | None = None,
) -> str:
    """非 SSE 调用入口；与 final_answer 使用相同的会话路由逻辑。"""
    saved_chart_memory = load_chart_context(session_id)
    recent_dialogue = load_recent_chats(session_id, limit=6)
    mode = detect_conversation_mode(question, saved_chart_memory)
    memory: list[dict[str, Any]] = []

    if mode == "followup":
        memory, relation_evidence = _prepare_followup_context(
            question,
            saved_chart_memory,
        )
        final_text = _generate_followup_answer(
            question,
            memory,
            recent_dialogue,
            relation_evidence,
        )
        memory.append(
            ActionResult(
                action_name="组合集全核验",
                prompt="复用会话命盘 + 本轮涉及流年",
                result=relation_evidence,
                success=not bool(relation_evidence.get("errors")),
                error="；".join(relation_evidence.get("errors") or []) or None,
            ).to_memory_item()
        )
    elif mode == "missing_chart":
        final_text = _missing_chart_answer()
    elif mode == "general":
        final_text = _generate_general_answer(question, recent_dialogue)
    else:
        planned = agent_plan(question)
        actions = adjust_format(planned)
        memory = process_actions(actions)
        if _memory_has_bazi_result(memory):
            memory = enrich_memory_with_liunian(memory)
            memory = enrich_memory_with_chart_rag(memory)
            relation_evidence = build_relation_evidence(memory)
            memory.append(
                ActionResult(
                    action_name="组合集全核验",
                    prompt="原局 + 当年大运 + 当年流年",
                    result=relation_evidence,
                    success=not bool(relation_evidence.get("errors")),
                    error="；".join(relation_evidence.get("errors") or []) or None,
                ).to_memory_item()
            )
            final_text = _generate_checked_answer(question, memory, relation_evidence)
        else:
            final_text = (
                _extract_chart_agent_answer(memory)
                or "排盘未完成。请确认已提供性别、公历出生日期和出生时间。"
            )

    persist_chat_record(
        session_id,
        user_id,
        question,
        final_text,
        retrieval_content=memory,
    )
    return final_text


if __name__ == "__main__":
    res = total_analysis("男，1983-04-01 22:00:00")
    print(res)
