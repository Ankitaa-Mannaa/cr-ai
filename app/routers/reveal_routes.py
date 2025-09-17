from fastapi import APIRouter, Depends
from app.services import anonymizer
from app.dependencies import get_current_user
from app.db.database import get_db
from sqlalchemy.orm import Session

router = APIRouter()

@router.post("/")
# def reveal_text(pseudonymized: str, user_id: int = Depends(get_current_user)):
def reveal_text(pseudonymized: str, user_id: int = 1, db: Session = Depends(get_db)):  # for testing will remove later
    real_text = anonymizer.deanonymize_text(user_id, pseudonymized)
    return {"real_text": real_text}
