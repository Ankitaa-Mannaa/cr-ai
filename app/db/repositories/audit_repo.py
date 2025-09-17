from sqlalchemy.orm import Session
from app.models.audit_log import AuditLog

def log_action(user_id: int, action: str, details: str, db: Session):
    entry = AuditLog(user_id=user_id, action=action, details=details)
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry

def get_logs(user_id: int, db: Session):
    return db.query(AuditLog).filter_by(user_id=user_id).all()
