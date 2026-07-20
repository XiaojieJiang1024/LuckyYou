from __future__ import annotations

import json
import os
from contextlib import contextmanager
from importlib import import_module
from typing import Any, Iterator, TypeVar

try:
    import redis
except ImportError:  # Redis 不是数据库写入的必需依赖
    redis = None  # type: ignore[assignment]

from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session as OrmSession

from .prompts import build_session_name_prompt

try:
    from backend.app.utils import logger
    from backend.app.utils.database import get_db
except ImportError:  # pragma: no cover - 依赖具体项目结构
    import logging

    logger = logging.getLogger(__name__)
    get_db = None  # type: ignore[assignment]

ModelType = TypeVar("ModelType")

def _get_openai_chat_class() -> type[Any]:
    """延迟导入模型客户端，避免数据库功能被 OpenAI 依赖阻塞。"""
    module_names = (
        "backend.app.service.core.agents.openai_chat",
        "openai_chat",
    )
    errors: list[str] = []
    for module_name in module_names:
        try:
            module = import_module(module_name)
            return getattr(module, "OpenAIChat")
        except (ImportError, AttributeError) as exc:
            errors.append(f"{module_name}: {exc}")
    raise RuntimeError(f"无法导入 OpenAIChat：{'; '.join(errors)}")


_MODEL_MODULE_CANDIDATES: dict[str, tuple[str, ...]] = {
    "Session": (
        "backend.app.models.session",
        "backend.app.models.sessions",
        "backend.app.models",
        "app.models.session",
        "app.models.sessions",
        "app.models",
    ),
    "Message": (
        "backend.app.models.message",
        "backend.app.models.messages",
        "backend.app.models",
        "app.models.message",
        "app.models.messages",
        "app.models",
    ),
}


def _load_model(model_name: str) -> type[Any]:
    """延迟加载 ORM 模型，避免本地调试时因项目包路径缺失而无法导入。"""
    candidates = _MODEL_MODULE_CANDIDATES.get(model_name, ())
    errors: list[str] = []

    for module_name in candidates:
        try:
            module = import_module(module_name)
            model = getattr(module, model_name)
            return model
        except (ImportError, AttributeError) as exc:
            errors.append(f"{module_name}: {exc}")

    searched = "、".join(candidates) or "未配置模块"
    detail = "; ".join(errors)
    raise RuntimeError(
        f"无法导入 ORM 模型 {model_name}。已尝试：{searched}。"
        f"请确认模型文件路径，或在 backend.app.models.__init__ 中导出该模型。"
        f"详细信息：{detail}"
    )


def get_redis_client() -> Any:
    """创建 Redis 客户端；连接在真正执行命令时建立。"""
    if redis is None:
        raise RuntimeError("未安装 redis 包，请执行：pip install redis")

    return redis.Redis(
        host=os.getenv("REDIS_HOST", "redis"),
        port=int(os.getenv("REDIS_PORT", "6379")),
        db=int(os.getenv("REDIS_DB", "0")),
        password=os.getenv("REDIS_PASSWORD") or None,
        decode_responses=True,
        socket_connect_timeout=float(os.getenv("REDIS_CONNECT_TIMEOUT", "3")),
    )


@contextmanager
def _database_session() -> Iterator[OrmSession]:
    """从项目的 ``get_db`` 获取会话，并保证最终正确关闭。"""
    if get_db is None:
        raise RuntimeError("未找到 backend.app.utils.database.get_db")

    resource = get_db()
    generator = resource if hasattr(resource, "__next__") else None
    db = next(generator) if generator is not None else resource

    if db is None:
        raise RuntimeError("get_db() 没有返回有效的数据库会话")

    try:
        yield db
    finally:
        if generator is not None:
            generator.close()
        else:
            db.close()


def _normalize_required_text(value: Any, field_name: str, max_length: int) -> str:
    """校验必填字符串，并与数据库字段长度保持一致。"""
    normalized = str(value or "").strip()
    if not normalized:
        raise ValueError(f"{field_name} 不能为空")
    if len(normalized) > max_length:
        raise ValueError(f"{field_name} 长度不能超过 {max_length} 个字符")
    return normalized


def _fallback_session_name(question: str, max_length: int = 24) -> str:
    normalized = " ".join(question.split())
    return normalized[:max_length] or "新会话"


def generate_session_name(user_question: str) -> str:
    """使用独立模型生成会话名，失败时退回到用户问题摘要。"""
    if not user_question or not user_question.strip():
        return "新会话"

    try:
        OpenAIChat = _get_openai_chat_class()
        client = OpenAIChat(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
            model=os.getenv("SESSION_MODEL"),
        )
        data = client.chat_json(
            build_session_name_prompt(user_question),
            response_format={"type": "json_object"},
        )
        session_name = str(data.get("session_name", "")).strip()
        # Session.session_name 为 String(255)。
        return (session_name or _fallback_session_name(user_question))[:255]
    except Exception:
        logger.exception("生成会话名称失败，使用回退名称")
        return _fallback_session_name(user_question)[:255]


def _serialize_retrieval_content(
    retrieval_content: Any,
    recommended_questions: Any = None,
    think: Any = None,
) -> str | None:
    """转换为 ``Message.retrieval_content`` 可保存的文本。

    新表没有 ``recommended_questions`` 和 ``think`` 两列。为了兼容旧调用，
    当它们存在时会与检索结果一起保存为 JSON；否则字符串检索结果直接原样保存。
    """
    if recommended_questions is None and think is None:
        if retrieval_content is None:
            return None
        if isinstance(retrieval_content, str):
            return retrieval_content
        return json.dumps(retrieval_content, ensure_ascii=False, default=str)

    payload = {
        "retrieval_content": retrieval_content,
        "recommended_questions": recommended_questions,
        "think": think,
    }
    return json.dumps(payload, ensure_ascii=False, default=str)


def write_chat_to_db(
    session_id: str,
    user_question: str,
    model_answer: str,
    retrieval_content: Any = None,
    recommended_questions: Any = None,
    think: Any = None,
) -> None:
    """使用 ``Message`` ORM 模型写入一条消息记录。

    参数 ``recommended_questions`` 和 ``think`` 为旧接口兼容参数；当前表结构没有
    对应列，因此它们会被合并进 ``retrieval_content`` JSON。
    """
    normalized_session_id = _normalize_required_text(session_id, "session_id", 16)
    normalized_question = _normalize_required_text(user_question, "user_question", 2_147_483_647)
    normalized_answer = _normalize_required_text(model_answer, "model_answer", 2_147_483_647)
    serialized_retrieval = _serialize_retrieval_content(
        retrieval_content,
        recommended_questions,
        think,
    )
    Message = _load_model("Message")

    try:
        with _database_session() as db:
            try:
                message = Message(
                    session_id=normalized_session_id,
                    user_question=normalized_question,
                    model_answer=normalized_answer,
                    retrieval_content=serialized_retrieval,
                )
                db.add(message)
                db.commit()
            except Exception:
                db.rollback()
                raise
        logger.info("对话数据插入成功：session_id=%s", normalized_session_id)
    except SQLAlchemyError as exc:
        logger.exception("写入对话数据失败：session_id=%s", normalized_session_id)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to write message to database: {exc}",
        ) from exc


def update_session_name(session_id: str, question: str, user_id: str) -> None:
    """会话不存在时创建 ``Session``；已存在时保持原名称不变。"""
    normalized_session_id = _normalize_required_text(session_id, "session_id", 16)
    normalized_user_id = _normalize_required_text(user_id, "user_id", 255)
    normalized_question = str(question or "").strip()

    if not normalized_question:
        logger.warning("问题为空，跳过创建会话：session_id=%s", normalized_session_id)
        return

    SessionModel = _load_model("Session")

    try:
        with _database_session() as db:
            try:
                existing = db.get(SessionModel, normalized_session_id)
                if existing is not None:
                    logger.info("会话已存在，跳过创建：session_id=%s", normalized_session_id)
                    return

                session = SessionModel(
                    session_id=normalized_session_id,
                    session_name=generate_session_name(normalized_question),
                    user_id=normalized_user_id,
                )
                db.add(session)
                db.commit()
                logger.info("会话创建成功：session_id=%s", normalized_session_id)
            except IntegrityError:
                # 并发请求可能同时判断会话不存在；主键冲突表示另一请求已成功创建。
                db.rollback()
                existing = db.get(SessionModel, normalized_session_id)
                if existing is not None:
                    logger.info("会话已由并发请求创建：session_id=%s", normalized_session_id)
                    return
                raise
            except Exception:
                db.rollback()
                raise
    except SQLAlchemyError as exc:
        logger.exception("创建会话失败：session_id=%s", normalized_session_id)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to create session in database: {exc}",
        ) from exc