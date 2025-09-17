from sqlalchemy import Column, Integer, String, ForeignKey, DateTime, func
from app.db.base import Base

class UserKnowledgeBase(Base):
    __tablename__ = "user_kb"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, index=True)
    namespace = Column(String, unique=True)   # Pinecone namespace e.g. user_123
    storage_path = Column(String)             # local folder path in knowledge_bases/
    created_at = Column(DateTime, server_default=func.now())
