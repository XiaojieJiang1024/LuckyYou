"""RAG 与排盘工具的统一封装。"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from datetime import date
from typing import Any, Callable

from dotenv import load_dotenv
from langchain_core.messages import ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

try:
    from .prompts import BAZI_AGENT_SYSTEM_PROMPT
    from .schemas import ToolExecution
except ImportError:  # 兼容直接运行当前目录脚本
    from prompts import BAZI_AGENT_SYSTEM_PROMPT
    from schemas import ToolExecution

load_dotenv()

from backend.app.service.core.api.retrieval import retrieve_content

from backend.app.tools.Calcucation import BaziResult
from backend.app.tools.LunarTime import ConvertLunar

try:
    from backend.app.utils import logger
except ImportError:  # pragma: no cover
    import logging

    logger = logging.getLogger(__name__)


def _coerce_date_component(value: Any, field_name: str) -> int:
    """将模型工具参数安全转换为整数，拒绝布尔值、小数和空字符串。"""

    if isinstance(value, bool):
        raise ValueError(f"{field_name} 必须为整数")
    if isinstance(value, int):
        return value

    text = str(value).strip()
    if not re.fullmatch(r"[+-]?\d+", text):
        raise ValueError(f"{field_name} 必须为整数，当前值为 {value!r}")
    return int(text)


@tool("ConvertLunar")
def convert_lunar_tool(year, month, day) -> str:
    """获取农历日期、生肖和干支等信息。"""
    year_value = _coerce_date_component(year, "year")
    month_value = _coerce_date_component(month, "month")
    day_value = _coerce_date_component(day, "day")
    date(year_value, month_value, day_value)
    result = ConvertLunar(year_value, month_value, day_value)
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


def _deserialize_json_like(value: Any) -> Any:
    """把工具返回的 JSON 字符串还原为结构化对象，避免最终提示词二次转义。"""
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text or text[0] not in "[{":
        return value
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return value


def _parse_rag_request(
        request: str | Mapping[str, Any],
        question: str | None = None,
) -> tuple[str, str]:
    """兼容结构化动作参数和旧版单字符串参数。"""
    if question is not None:
        index_name = str(request).strip()
        query = question.strip()
        if not index_name or not query:
            raise ValueError("RAG 的 indexNames 和 question 均不能为空")
        return index_name, query

    if isinstance(request, Mapping):
        index_name = str(request.get("indexNames", "")).strip()
        query = str(request.get("question", "")).strip()
        if not index_name or not query:
            raise ValueError("本地文档搜索参数必须包含 indexNames 和 question")
        return index_name, query

    text = str(request or "").strip()
    if not text:
        raise ValueError("本地文档搜索参数不能为空")

    # 新版规划器会把参数对象编码为 JSON 字符串。
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, Mapping):
        return _parse_rag_request(parsed)

    # 兼容少量旧格式：indexNames=... question=...
    index_match = re.search(r"indexNames\s*=\s*[\"']?([^,，\s\"']+)", text)
    question_match = re.search(r"question\s*=\s*[\"']?(.+?)[\"']?$", text)
    if index_match and question_match:
        return index_match.group(1).strip(), question_match.group(1).strip()

    # 旧调用只有关键词时，默认查《三命通会》，至少不会再因缺参直接失败。
    return "三命通会的结果", text


TIANGAN = "甲乙丙丁戊己庚辛壬癸"
DIZHI = "子丑寅卯辰巳午未申酉戌亥"


def year_ganzhi(year: int) -> str:
    # 1984 年为甲子年
    offset = year - 1984
    return TIANGAN[offset % 10] + DIZHI[offset % 12]


def LiuNianResult(start_year: int, end_year: int) -> list[dict]:
    return [
        {
            "year": year,
            "ganzhi": year_ganzhi(year),
        }
        for year in range(start_year, end_year + 1)
    ]


def rag_look(
        indexNames: str | Mapping[str, Any],
        question: str | None = None,
) -> list[dict[str, Any]]:
    """检索本地资料；兼容旧版关键字参数和新版结构化单参数。"""
    index_name, query = _parse_rag_request(indexNames, question)
    logger.info("执行本地资料检索：index=%s, question=%s", index_name, query)
    raw_result = retrieve_content(indexNames=index_name, question=query)
    if not raw_result:
        return []
    return raw_result


def convert_chart(user_input: str, *, max_rounds: int = 3) -> dict[str, Any]:
    """执行排盘 Agent，并将完整、结构化工具结果和模型总结一起返回。"""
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
                raw_result = handler(tool_args)
                # ToolMessage 仍使用字符串；memory 中保留结构化对象供最终模型读取。
                execution.result = _deserialize_json_like(raw_result)
                tool_content = raw_result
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
