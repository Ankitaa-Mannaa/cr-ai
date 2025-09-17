from sqlalchemy.orm import Session
from app.models.user_kb import UserKnowledgeBase

def create_kb(user_id: int, namespace: str, storage_path: str, db: Session):
    kb = UserKnowledgeBase(user_id=user_id, namespace=namespace, storage_path=storage_path)
    db.add(kb)
    db.commit()
    db.refresh(kb)
    return kb

def get_kb(user_id: int, db: Session):
    return db.query(UserKnowledgeBase).filter_by(user_id=user_id).first()
