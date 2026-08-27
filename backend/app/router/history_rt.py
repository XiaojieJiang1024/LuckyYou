import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.app.exceptions.auth import InvalidTokenError, MissingTokenError
from backend.app.models.message import Message
from backend.app.models.session import Session as SessionModel
from backend.app.models.user import User
from backend.app.schemas.message import SessionListResponse, SessionResponse
from backend.app.utils.database import get_db

router = APIRouter()


async def get_current_user_id(
    token: str = Query(..., description="登录后返回的 user_uuid，用作访问令牌"),
    db: Session = Depends(get_db),
) -> str:
    """从 query 参数 token 校验并返回当前用户的 user_uuid。

    与 chat_rt 中基于请求体的 get_current_user 并列：GET 接口通过 query 传 token。
    """
    if not token:
        raise MissingTokenError()
    user = db.query(User).filter(User.user_uuid == token).first()
    if user is None:
        raise InvalidTokenError()
    return token


def _parse_retrieval_content(raw: str | None) -> Any:
    """retrieval_content 以 JSON 字符串存储，尽量还原为结构化对象。"""
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return raw


@router.get("/get_messages/")
async def get_messages_by_session_id(
    session_id: str = Query(..., description="会话 ID"),
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """返回指定会话的消息列表；会话必须属于当前用户，否则 404。"""
    session = db.get(SessionModel, session_id)
    if session is None or session.user_id != user_id:
        raise HTTPException(status_code=404, detail="会话不存在或无权访问")

    messages = (
        db.query(Message)
        .filter(Message.session_id == session_id)
        .order_by(Message.create_time)
        .all()
    )
    return [
        {
            "message_id": str(message.message_id) if message.message_id else None,
            "session_id": message.session_id,
            "user_question": message.user_question,
            "model_answer": message.model_answer,
            "create_time": (
                message.create_time.strftime("%Y-%m-%d %H:%M:%S")
                if message.create_time
                else None
            ),
            "retrieval_content": _parse_retrieval_content(message.retrieval_content),
        }
        for message in messages
    ]


@router.get("/get_sessions/", response_model=SessionListResponse)
async def get_sessions_by_user_id(
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    """返回当前用户的全部会话，按更新时间倒序。"""
    sessions = (
        db.query(SessionModel)
        .filter(SessionModel.user_id == user_id)
        .order_by(SessionModel.updated_at.desc())
        .all()
    )
    return {
        "user_id": user_id,
        "sessions": [
            SessionResponse(
                session_id=session.session_id,
                session_name=session.session_name,
                user_id=session.user_id,
                created_at=(
                    session.created_at.strftime("%Y-%m-%d %H:%M:%S")
                    if session.created_at
                    else ""
                ),
                updated_at=(
                    session.updated_at.strftime("%Y-%m-%d %H:%M:%S")
                    if session.updated_at
                    else ""
                ),
            )
            for session in sessions
        ],
    }
