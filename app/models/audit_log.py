from sqlalchemy import Column, Integer, String, DateTime, func
from app.db.base import Base

class AuditLog(Base):
    __tablename__ = "audit_log"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, index=True)
    action = Column(String, nullable=False)     # e.g. "ANONYMIZED", "DEANONYMIZED", "QUERY"
    details = Column(String, nullable=True)     # free text (what entity was affected)
    created_at = Column(DateTime, server_default=func.now())
