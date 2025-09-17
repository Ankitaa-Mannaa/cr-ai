from sqlalchemy.orm import Session
from app.models.pseudonym_map import PseudonymMap
import hashlib

def get_or_create(user_id: int, real_value: str, db: Session):
    pseudo = "PSEUDO_" + hashlib.sha256(real_value.encode()).hexdigest()[:8]
    obj = db.query(PseudonymMap).filter_by(user_id=user_id, real_value=real_value).first()
    if not obj:
        obj = PseudonymMap(user_id=user_id, real_value=real_value, pseudo_value=pseudo)
        db.add(obj)
        db.commit()
        db.refresh(obj)
    return obj

def lookup(user_id: int, pseudo_value: str, db: Session):
    obj = db.query(PseudonymMap).filter_by(user_id=user_id, pseudo_value=pseudo_value).first()
    return obj.real_value if obj else None
