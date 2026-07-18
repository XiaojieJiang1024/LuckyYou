"""聊天规划、动作执行、审阅与最终回答流程。"""

from __future__ import annotations

import json
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from typing import Any

try:
    from backend.app.service.core.agents.openai_chat import OpenAIChat
except ImportError:
    from openai_chat import OpenAIChat

try:
    from backend.app.utils import logger
except ImportError:  # pragma: no cover
    import logging

    logger = logging.getLogger(__name__)

from .prompts import build_final_prompt, build_plan_prompt, build_reflection_prompt
from .schemas import Action, ActionResult
from .tool_service import convert_chart, rag_look

ActionHandler = Callable[[str], Any]
ACTION_HANDLERS: dict[str, ActionHandler] = {
    "本地文档搜索": rag_look,
    "自动排盘": convert_chart,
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
        if isinstance(prompts, str):
            prompts = [prompts]
        if action_name not in ACTION_HANDLERS or not isinstance(prompts, list):
            continue
        clean_prompts = [str(prompt).strip() for prompt in prompts if str(prompt).strip()]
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
            if isinstance(prompts, str):
                prompts = [prompts]

        for prompt in prompts or []:
            prompt_text = str(prompt).strip()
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
    yield _sse_event(
        "message",
        {
            "role": "agent",
            "stage": "actions_completed",
            "content": "工具调用与资料检索已完成。",
            "result_count": len(memory),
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
    review = reflection(question, memory)
    prompt = build_final_prompt(question, memory, review)
    return OpenAIChat().chat(prompt)
