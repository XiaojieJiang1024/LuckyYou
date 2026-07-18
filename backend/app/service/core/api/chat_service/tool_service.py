"""RAG 与排盘工具的统一封装。"""

from __future__ import annotations

import json
import os
from typing import Any, Callable

from dotenv import load_dotenv
from langchain_core.messages import ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from .prompts import BAZI_AGENT_SYSTEM_PROMPT
from .schemas import ToolExecution

load_dotenv()

try:
    from app.service.core.api.retrieval import retrieve_content
except ImportError:
    from backend.app.service.core.api.retrieval import retrieve_content

from backend.app.tools.Calcucation import BaziResult
from backend.app.tools.LunarTime import ConvertLunar

try:
    from backend.app.utils import logger
except ImportError:  # pragma: no cover
    import logging

    logger = logging.getLogger(__name__)


@tool("ConvertLunar")
def convert_lunar_tool() -> str:
    """获取农历日期、生肖和干支等信息。"""
    result = ConvertLunar()
    return _serialize_tool_result(result)


@tool("BaziResult")
def bazi_result_tool(gender: str, birth_day: str, birth_hour: str) -> str:
    """根据性别、公历出生日期和出生时间生成八字排盘。"""
    gender = gender.strip()
    if gender not in {"男", "女"}:
        raise ValueError("gender 必须为“男”或“女”")
    if not birth_day.strip():
        raise ValueError("birth_day 不能为空")
    if not birth_hour.strip():
        raise ValueError("birth_hour 不能为空")

    result = BaziResult(
        gender=gender,
        birth_day=birth_day.strip(),
        birth_hour=birth_hour.strip(),
    )
    return _serialize_tool_result(result)


BAZI_TOOLS = [convert_lunar_tool, bazi_result_tool]
BAZI_TOOL_MAP: dict[str, Callable[..., str]] = {
    tool_item.name: tool_item.invoke for tool_item in BAZI_TOOLS
}


def _serialize_tool_result(result: Any) -> str:
    if isinstance(result, str):
        return result
    return json.dumps(result, ensure_ascii=False, default=str)


def rag_look(question: str) -> list[dict[str, Any]]:
    """检索本地资料，始终返回结构化列表。"""
    if not question or not question.strip():
        return []

    raw_result = retrieve_content("三命通会的结果", question)
    if not raw_result:
        return []

    if isinstance(raw_result, dict):
        items = [raw_result]
    elif isinstance(raw_result, tuple) and raw_result:
        # 兼容 retrieve_content 返回 (results, metadata) 的情况。
        primary = raw_result[0]
        if isinstance(primary, dict):
            items = [primary]
        elif isinstance(primary, (list, tuple)):
            items = list(primary)
        else:
            items = [primary]
    elif isinstance(raw_result, (list, tuple)):
        items = list(raw_result)
    else:
        items = [raw_result]

    normalized: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, dict):
            normalized.append(
                {
                    "id": item.get("id"),
                    "document_name": item.get("document_name", ""),
                    "content_with_weight": item.get("content_with_weight", ""),
                    "score": item.get("score") or item.get("weight"),
                }
            )
        else:
            normalized.append(
                {
                    "id": None,
                    "document_name": "",
                    "content_with_weight": str(item),
                    "score": None,
                }
            )
    return normalized


def convert_chart(user_input: str, *, max_rounds: int = 3) -> dict[str, Any]:
    """执行排盘 Agent，并将工具结果和模型总结一起返回。"""
    if not user_input or not user_input.strip():
        raise ValueError("user_input 不能为空")

    llm = ChatOpenAI(
        model=os.getenv("BAZI_AGENT_MODEL", "gpt-4o-mini"),
        temperature=float(os.getenv("BAZI_AGENT_TEMPERATURE", "0.2")),
    )
    llm_with_tools = llm.bind_tools(BAZI_TOOLS)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", BAZI_AGENT_SYSTEM_PROMPT),
            ("human", "{input}"),
        ]
    )
    messages = prompt.format_messages(input=user_input)
    executions: list[ToolExecution] = []

    for _ in range(max_rounds):
        response = llm_with_tools.invoke(messages)
        messages.append(response)
        tool_calls = getattr(response, "tool_calls", None) or []

        if not tool_calls:
            content = response.content
            if isinstance(content, list):
                content = json.dumps(content, ensure_ascii=False, default=str)
            return {
                "answer": str(content or "").strip(),
                "tool_results": [item.to_dict() for item in executions],
            }

        # 强制 ConvertLunar 先于 BaziResult 执行，避免并行工具调用导致顺序不确定。
        ordered_calls = sorted(
            tool_calls,
            key=lambda call: 0 if call.get("name") == "ConvertLunar" else 1,
        )
        for tool_call in ordered_calls:
            tool_name = str(tool_call.get("name", ""))
            tool_args = tool_call.get("args") or {}
            tool_id = str(tool_call.get("id", ""))
            execution = ToolExecution(name=tool_name, arguments=dict(tool_args))

            try:
                handler = BAZI_TOOL_MAP.get(tool_name)
                if handler is None:
                    raise ValueError(f"未知工具：{tool_name}")
                result = handler(tool_args)
                execution.result = result
                tool_content = result
            except Exception as exc:
                execution.error = str(exc)
                tool_content = f"工具调用失败：{exc}"
                logger.exception("排盘工具调用失败：%s", tool_name)

            executions.append(execution)
            messages.append(
                ToolMessage(
                    content=str(tool_content),
                    tool_call_id=tool_id,
                    name=tool_name,
                )
            )

    return {
        "answer": "工具调用轮次已达到上限，请检查输入信息或模型工具调用配置。",
        "tool_results": [item.to_dict() for item in executions],
    }
