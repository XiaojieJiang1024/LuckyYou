"""会话命名、Redis 与数据库持久化。"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from typing import Any, Iterator

import redis
from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

try:
    from backend.app.service.core.agents.openai_chat import OpenAIChat
except ImportError:  # 便于把这些文件放在同一目录进行本地调试
    from openai_chat import OpenAIChat

from .prompts import build_session_name_prompt

try:
    from backend.app.utils import logger
    from backend.app.utils.database import get_db
except ImportError:  # pragma: no cover - 依赖具体项目结构
    import logging

    logger = logging.getLogger(__name__)
    get_db = None  # type: ignore[assignment]


def get_redis_client() -> redis.Redis:
    """创建 Redis 客户端；连接在真正执行命令时建立。"""
    return redis.Redis(
        host=os.getenv("REDIS_HOST", "redis"),
        port=int(os.getenv("REDIS_PORT", "6379")),
        db=int(os.getenv("REDIS_DB", "0")),
        password=os.getenv("REDIS_PASSWORD") or None,
        decode_responses=True,
        socket_connect_timeout=float(os.getenv("REDIS_CONNECT_TIMEOUT", "3")),
    )


@contextmanager
def _database_session() -> Iterator[Any]:
    if get_db is None:
        raise RuntimeError("未找到 backend.app.utils.database.get_db")

    generator = get_db()
    db = next(generator)
    try:
        yield db
    finally:
        try:
            generator.close()
        except Exception:
            db.close()


def _fallback_session_name(question: str, max_length: int = 24) -> str:
    normalized = " ".join(question.split())
    return normalized[:max_length] or "新会话"


def generate_session_name(user_question: str) -> str:
    """使用独立模型生成会话名，失败时退回到用户问题摘要。"""
    if not user_question or not user_question.strip():
        return "新会话"

    try:
        client = OpenAIChat(
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            base_url=os.getenv("DASHSCOPE_BASE_URL"),
            model=os.getenv("SESSION_NAME_MODEL", "qwen2.5-72b-instruct"),
        )
        data = client.chat_json(
            build_session_name_prompt(user_question),
            response_format={"type": "json_object"},
        )
        session_name = str(data.get("session_name", "")).strip()
        return session_name or _fallback_session_name(user_question)
    except Exception:
        logger.exception("生成会话名称失败，使用回退名称")
        return _fallback_session_name(user_question)


def write_chat_to_db(
    session_id: str,
    user_question: str,
    model_answer: str,
    retrieval_content: Any,
    recommended_questions: Any = None,
    think: Any = None,
) -> None:
    """写入一条消息记录。"""
    documents_json = json.dumps(retrieval_content, ensure_ascii=False, default=str)

    try:
        with _database_session() as db:
            try:
                db.execute(
                    text(
                        """
                        INSERT INTO messages (
                            session_id,
                            user_question,
                            model_answer,
                            documents,
                            recommended_questions,
                            think
                        ) VALUES (
                            :session_id,
                            :user_question,
                            :model_answer,
                            :documents,
                            :recommended_questions,
                            :think
                        )
                        """
                    ),
                    {
                        "session_id": session_id,
                        "user_question": user_question,
                        "model_answer": model_answer,
                        "documents": documents_json,
                        "recommended_questions": recommended_questions,
                        "think": think,
                    },
                )
                db.commit()
            except Exception:
                db.rollback()
                raise
        logger.info("对话数据插入成功")
    except Exception as exc:
        logger.exception("写入对话数据失败")
        raise HTTPException(status_code=500, detail=f"Failed to write to database: {exc}") from exc


def update_session_name(session_id: str, question: str, user_id: str) -> None:
    """会话不存在时生成名称并插入；已存在时不重复更新。"""
    if not session_id:
        raise ValueError("session_id 不能为空")
    if not user_id:
        raise ValueError("user_id 不能为空")
    if not question or not question.strip():
        logger.warning("问题为空，跳过创建会话：%s", session_id)
        return

    try:
        with _database_session() as db:
            try:
                exists = db.execute(
                    text("SELECT 1 FROM sessions WHERE session_id = :session_id"),
                    {"session_id": session_id},
                ).scalar()
                if exists:
                    logger.info("Session %s 已存在，跳过创建", session_id)
                    return

                db.execute(
                    text(
                        """
                        INSERT INTO sessions (session_id, user_id, session_name)
                        VALUES (:session_id, :user_id, :session_name)
                        """
                    ),
                    {
                        "session_id": session_id,
                        "user_id": user_id,
                        "session_name": generate_session_name(question),
                    },
                )
                db.commit()
            except Exception:
                db.rollback()
                raise
        logger.info("会话 %s 创建成功", session_id)
    except SQLAlchemyError as exc:
        logger.exception("创建会话失败")
        raise HTTPException(status_code=500, detail=f"Database operation failed: {exc}") from exc
