from sqlalchemy import Column, Integer, String
from backend.app.models.base import Base

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    username = Column(String(50), unique=True, nullable=False)
    user_uuid = Column(String(36), unique=True, nullable=False)
    password_hash = Column(String(100), nullable=False)
