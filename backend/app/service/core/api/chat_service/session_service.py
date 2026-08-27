from __future__ import annotations

import json
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import import_module
from typing import Any, Iterator, TypeVar

try:
    import redis
except ImportError:  # Redis 不是数据库写入的必需依赖
    redis = None  # type: ignore[assignment]

from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session as OrmSession

try:
    from .prompts import build_session_name_prompt
except ImportError:  # 兼容直接运行当前目录脚本
    from prompts import build_session_name_prompt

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


def _positive_int_env(name: str, default: int) -> int:
    """读取正整数环境变量，配置异常时回退到默认值。"""
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        logger.warning("环境变量 %s=%r 不是整数，使用默认值 %s", name, raw_value, default)
        return default
    if value <= 0:
        logger.warning("环境变量 %s=%r 必须大于 0，使用默认值 %s", name, raw_value, default)
        return default
    return value


def _recent_chat_key(session_id: str) -> str:
    prefix = os.getenv("REDIS_RECENT_CHAT_KEY_PREFIX", "chat:recent").strip() or "chat:recent"
    return f"{prefix}:{session_id}"


def _chart_context_key(session_id: str) -> str:
    """返回会话级命盘上下文的 Redis Key。

    命盘上下文与普通聊天记录分开保存，避免每一轮最近对话都重复写入体积较大的
    BaziResult、流年和 RAG 结果。
    """
    prefix = os.getenv("REDIS_CHART_CONTEXT_KEY_PREFIX", "chat:chart").strip() or "chat:chart"
    return f"{prefix}:{session_id}"


def _decode_retrieval_content(value: Any) -> Any:
    """还原 messages.retrieval_content 中可能存在的多层 JSON。"""
    current = value
    for _ in range(3):
        if not isinstance(current, str):
            break
        text = current.strip()
        if not text or text[0] not in "[{":
            break
        try:
            current = json.loads(text)
        except json.JSONDecodeError:
            break

    # 兼容旧接口把 retrieval_content 包在一个对象里的情况。
    if isinstance(current, dict) and "retrieval_content" in current:
        return _decode_retrieval_content(current.get("retrieval_content"))
    return current


def _contains_chart_context(value: Any) -> bool:
    """判断检索内容中是否包含成功的自动排盘结果。"""
    decoded = _decode_retrieval_content(value)
    if not isinstance(decoded, list):
        return False

    for item in decoded:
        if not isinstance(item, dict):
            continue
        if item.get("动作") != "自动排盘" or not item.get("成功", True):
            continue
        result = _decode_retrieval_content(item.get("结果"))
        if not isinstance(result, dict):
            continue
        tool_results = result.get("tool_results")
        if not isinstance(tool_results, list):
            continue
        if any(
            isinstance(tool_result, dict)
            and tool_result.get("name") == "BaziResult"
            and not tool_result.get("error")
            and tool_result.get("result") is not None
            for tool_result in tool_results
        ):
            return True
    return False


def save_chart_context_to_redis(
    session_id: str,
    retrieval_content: Any,
    *,
    redis_client: Any | None = None,
    ttl_seconds: int | None = None,
) -> bool:
    """保存当前会话最近一次有效命盘上下文。"""
    normalized_session_id = _normalize_required_text(session_id, "session_id", 16)
    decoded = _decode_retrieval_content(retrieval_content)
    if not _contains_chart_context(decoded):
        return False

    expire_seconds = (
        _positive_int_env("REDIS_CHART_CONTEXT_TTL_SECONDS", 30 * 24 * 60 * 60)
        if ttl_seconds is None
        else ttl_seconds
    )
    if expire_seconds <= 0:
        raise ValueError("ttl_seconds 必须大于 0")

    if redis_client is None and redis is None:
        logger.warning("未安装 redis 包，跳过命盘上下文写入")
        return False

    payload = json.dumps(decoded, ensure_ascii=False, default=str)
    key = _chart_context_key(normalized_session_id)
    try:
        client = redis_client or get_redis_client()
        pipeline = client.pipeline(transaction=True)
        pipeline.set(key, payload)
        pipeline.expire(key, expire_seconds)
        pipeline.execute()
        logger.info("命盘上下文已写入 Redis：session_id=%s", normalized_session_id)
        return True
    except Exception:
        logger.exception("命盘上下文写入 Redis 失败：session_id=%s", normalized_session_id)
        return False


def get_chart_context_from_redis(
    session_id: str,
    *,
    redis_client: Any | None = None,
) -> list[dict[str, Any]]:
    """读取会话最近一次有效命盘上下文。"""
    normalized_session_id = _normalize_required_text(session_id, "session_id", 16)
    if redis_client is None and redis is None:
        return []

    try:
        client = redis_client or get_redis_client()
        raw = client.get(_chart_context_key(normalized_session_id))
    except Exception:
        logger.exception("读取 Redis 命盘上下文失败：session_id=%s", normalized_session_id)
        return []

    decoded = _decode_retrieval_content(raw)
    if _contains_chart_context(decoded) and isinstance(decoded, list):
        return [dict(item) if isinstance(item, dict) else item for item in decoded]
    return []


def get_latest_chart_context_from_db(session_id: str) -> list[dict[str, Any]]:
    """从数据库倒序查找最近一条包含 BaziResult 的检索上下文。"""
    normalized_session_id = _normalize_required_text(session_id, "session_id", 16)
    Message = _load_model("Message")

    try:
        with _database_session() as db:
            rows = (
                db.query(Message)
                .filter(Message.session_id == normalized_session_id)
                .filter(Message.retrieval_content.isnot(None))
                .order_by(Message.create_time.desc())
                .limit(_positive_int_env("DB_CHART_CONTEXT_SCAN_LIMIT", 20))
                .all()
            )
    except Exception:
        logger.exception("从数据库读取命盘上下文失败：session_id=%s", normalized_session_id)
        return []

    for row in rows:
        decoded = _decode_retrieval_content(getattr(row, "retrieval_content", None))
        if _contains_chart_context(decoded) and isinstance(decoded, list):
            return [dict(item) if isinstance(item, dict) else item for item in decoded]
    return []


def load_chart_context(session_id: str | None) -> list[dict[str, Any]]:
    """优先从 Redis、失败时从数据库恢复会话级命盘上下文。"""
    normalized_session_id = str(session_id or "").strip()
    if not normalized_session_id:
        return []

    context = get_chart_context_from_redis(normalized_session_id)
    if context:
        return context

    context = get_latest_chart_context_from_db(normalized_session_id)
    if context:
        # 数据库恢复成功后回填 Redis；失败不影响返回。
        save_chart_context_to_redis(normalized_session_id, context)
    return context


def save_recent_chat_to_redis(
    session_id: str,
    user_question: str,
    model_answer: str,
    *,
    user_id: str | None = None,
    created_at: datetime | None = None,
    redis_client: Any | None = None,
    max_messages: int | None = None,
    ttl_seconds: int | None = None,
) -> bool:
    """把一轮对话保存到 Redis，并仅保留最近若干轮。

    Redis 数据结构为 List，元素按时间从旧到新排列。默认保留 20 轮，
    默认过期时间为 7 天，可分别通过 ``REDIS_RECENT_CHAT_MAX_MESSAGES``
    和 ``REDIS_RECENT_CHAT_TTL_SECONDS`` 调整。
    """
    normalized_session_id = _normalize_required_text(session_id, "session_id", 16)
    normalized_question = _normalize_required_text(user_question, "user_question", 2_147_483_647)
    normalized_answer = _normalize_required_text(model_answer, "model_answer", 2_147_483_647)
    normalized_user_id = str(user_id or "").strip() or None

    keep_count = (
        _positive_int_env("REDIS_RECENT_CHAT_MAX_MESSAGES", 20)
        if max_messages is None
        else max_messages
    )
    expire_seconds = (
        _positive_int_env("REDIS_RECENT_CHAT_TTL_SECONDS", 7 * 24 * 60 * 60)
        if ttl_seconds is None
        else ttl_seconds
    )
    if keep_count <= 0:
        raise ValueError("max_messages 必须大于 0")
    if expire_seconds <= 0:
        raise ValueError("ttl_seconds 必须大于 0")

    timestamp = created_at or datetime.now(timezone.utc)
    payload = json.dumps(
        {
            "session_id": normalized_session_id,
            "user_id": normalized_user_id,
            "user_question": normalized_question,
            "model_answer": normalized_answer,
            "created_at": timestamp.isoformat(),
        },
        ensure_ascii=False,
        default=str,
    )

    if redis_client is None and redis is None:
        logger.warning("未安装 redis 包，跳过最近对话写入")
        return False

    key = _recent_chat_key(normalized_session_id)
    try:
        client = redis_client or get_redis_client()
        pipeline = client.pipeline(transaction=True)
        pipeline.rpush(key, payload)
        pipeline.ltrim(key, -keep_count, -1)
        pipeline.expire(key, expire_seconds)
        pipeline.execute()
        logger.info("最近对话已写入 Redis：session_id=%s", normalized_session_id)
        return True
    except Exception:
        logger.exception("最近对话写入 Redis 失败：session_id=%s", normalized_session_id)
        return False


def get_recent_chats_from_redis(
    session_id: str,
    *,
    limit: int | None = None,
    redis_client: Any | None = None,
) -> list[dict[str, Any]]:
    """读取某会话最近对话，返回顺序为从旧到新。"""
    normalized_session_id = _normalize_required_text(session_id, "session_id", 16)
    fetch_limit = (
        _positive_int_env("REDIS_RECENT_CHAT_MAX_MESSAGES", 20)
        if limit is None
        else limit
    )
    if fetch_limit <= 0:
        raise ValueError("limit 必须大于 0")

    if redis_client is None and redis is None:
        logger.warning("未安装 redis 包，无法读取最近对话")
        return []

    key = _recent_chat_key(normalized_session_id)
    try:
        client = redis_client or get_redis_client()
        raw_items = client.lrange(key, -fetch_limit, -1)
    except Exception:
        logger.exception("读取 Redis 最近对话失败：session_id=%s", normalized_session_id)
        return []

    chats: list[dict[str, Any]] = []
    for raw_item in raw_items:
        try:
            item = json.loads(raw_item)
        except (TypeError, json.JSONDecodeError):
            logger.warning("跳过无法解析的 Redis 最近对话：session_id=%s", normalized_session_id)
            continue
        if isinstance(item, dict):
            chats.append(item)
    return chats


def get_recent_chats_from_db(
    session_id: str,
    *,
    limit: int = 6,
) -> list[dict[str, Any]]:
    """读取数据库中的最近对话，返回顺序为从旧到新。"""
    normalized_session_id = _normalize_required_text(session_id, "session_id", 16)
    if limit <= 0:
        raise ValueError("limit 必须大于 0")
    Message = _load_model("Message")

    try:
        with _database_session() as db:
            rows = (
                db.query(Message)
                .filter(Message.session_id == normalized_session_id)
                .order_by(Message.create_time.desc())
                .limit(limit)
                .all()
            )
    except Exception:
        logger.exception("从数据库读取最近对话失败：session_id=%s", normalized_session_id)
        return []

    chats = [
        {
            "session_id": normalized_session_id,
            "user_question": getattr(row, "user_question", ""),
            "model_answer": getattr(row, "model_answer", ""),
            "created_at": str(getattr(row, "create_time", "") or ""),
        }
        for row in reversed(rows)
    ]
    return chats


def load_recent_chats(session_id: str | None, *, limit: int = 6) -> list[dict[str, Any]]:
    """优先读取 Redis 最近对话，Redis 不可用时回退数据库。"""
    normalized_session_id = str(session_id or "").strip()
    if not normalized_session_id:
        return []
    chats = get_recent_chats_from_redis(normalized_session_id, limit=limit)
    return chats or get_recent_chats_from_db(normalized_session_id, limit=limit)


def persist_chat_record(
    session_id: str | None,
    user_id: str | None,
    user_question: str,
    model_answer: str,
    retrieval_content: Any = None,
    *,
    recommended_questions: Any = None,
    think: Any = None,
) -> dict[str, bool]:
    """统一持久化会话、消息和 Redis 最近对话。

    这是聊天主流程使用的容错入口。任一存储失败都会记录日志，但不会让模型回答
    失败。返回值可用于监控每个存储步骤是否成功。旧调用未传 ``session_id`` 时，
    会直接跳过持久化。
    """
    status = {
        "session": False,
        "message": False,
        "redis": False,
        "context": False,
    }
    normalized_session_id = str(session_id or "").strip()
    if not normalized_session_id:
        logger.debug("未提供 session_id，跳过会话持久化")
        return status

    normalized_user_id = str(user_id or "").strip()
    if normalized_user_id:
        try:
            update_session_name(normalized_session_id, user_question, normalized_user_id)
            status["session"] = True
        except Exception:
            logger.exception("创建或确认会话失败，但继续保存其他会话数据：session_id=%s", normalized_session_id)
    else:
        logger.warning("未提供 user_id，跳过 sessions 表写入：session_id=%s", normalized_session_id)

    try:
        write_chat_to_db(
            normalized_session_id,
            user_question,
            model_answer,
            retrieval_content,
            recommended_questions,
            think,
        )
        status["message"] = True
    except Exception:
        logger.exception("messages 表写入失败，但不影响主回答：session_id=%s", normalized_session_id)

    try:
        status["redis"] = save_recent_chat_to_redis(
            normalized_session_id,
            user_question,
            model_answer,
            user_id=normalized_user_id or None,
        )
    except Exception:
        logger.exception("Redis 最近对话持久化失败，但不影响主回答：session_id=%s", normalized_session_id)

    try:
        status["context"] = save_chart_context_to_redis(
            normalized_session_id,
            retrieval_content,
        )
    except Exception:
        logger.exception("命盘上下文持久化失败，但不影响主回答：session_id=%s", normalized_session_id)

    return status

