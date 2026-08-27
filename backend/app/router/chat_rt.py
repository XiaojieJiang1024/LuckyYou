import uuid

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, Query, Body, HTTPException
from sqlalchemy.orm import Session
from starlette.responses import StreamingResponse

from backend.app.exceptions.auth import InvalidTokenError, MissingTokenError, SessionCreateError, SearchError, AuthError
from backend.app.models.user import User
from backend.app.models.session import Session as SessionModel
from backend.app.schemas.chat import LoginResponse, SessionResponse, TokenRequest, ChatRequest
from backend.app.service.core.api.chat import final_answer
from backend.app.service.core.api.retrieval import retrieve_content
from backend.app.utils.database import get_db
from backend.app.utils import logger

load_dotenv()

router = APIRouter()


async def get_current_user(
        body: TokenRequest,
        db: Session = Depends(get_db),
) -> str:
    """从请求体的 token 字段中提取 user_uuid，校验并返回 user_uuid"""
    user_uuid = body.token
    if not user_uuid:
        raise MissingTokenError()
    user = db.query(User).filter(User.user_uuid == user_uuid).first()
    if not user:
        raise InvalidTokenError()
    return user_uuid


@router.post("/create_session", response_model=SessionResponse)
async def create_session(
        user_uuid: str = Depends(get_current_user),
        db: Session = Depends(get_db),
):
    """使用 UUID 创建会话，无需 JWT 认证"""
    try:
        session_id = str(uuid.uuid4()).replace("-", "")[:16]

        new_session = SessionModel(
            session_id=session_id,
            session_name="新对话",
            user_id=user_uuid,
        )
        db.add(new_session)
        db.commit()

        return SessionResponse(
            session_id=session_id,
            status="success",
            message="Session created successfully",
        )
    except Exception as e:
        raise SessionCreateError(detail=str(e))


@router.get("/login", response_model=LoginResponse)
async def login(
        username: str = Query(..., description="用户名"),
        db: Session = Depends(get_db),
):
    """通过用户名登录/注册，自动生成 UUID 作为用户唯一标识"""
    user = db.query(User).filter(User.username == username).first()
    if not user:
        user_uuid = str(uuid.uuid4())
        new_user = User(
            username=username,
            user_uuid=user_uuid,
            password_hash="",
        )
        db.add(new_user)
        db.commit()
        return LoginResponse(
            user_uuid=user_uuid,
            username=username,
            status="register",
            message="新用户注册成功",
        )

    return LoginResponse(
        user_uuid=user.user_uuid,
        username=username,
        status="login",
        message="用户已存在，返回已有 UUID",
    )


@router.post("/chat_on_docs")
async def chat_on_docs(
        session_id: str = Query(...),
        request: ChatRequest = Body(...),
        user_uuid: str = Depends(get_current_user),
):
    if not user_uuid:
        raise MissingTokenError

    question = request.message.strip()

    if not question:
        raise ValueError("消息不能为空")

    return StreamingResponse(
        final_answer(
            user_query=question,
            session_id=session_id,
            user_id=user_uuid,
        ),
        media_type="text/event-stream",
    )
