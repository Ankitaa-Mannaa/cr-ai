from fastapi import APIRouter, UploadFile, Depends
from app.services import pii_service, coref_service, anonymizer, retriever
from app.dependencies import get_current_user
from app.db.database import get_db
from sqlalchemy.orm import Session

router = APIRouter()

@router.post("/")
# async def upload_file(file: UploadFile, user_id: int = Depends(get_current_user)):
async def upload_file(file: UploadFile, user_id: int = 1, db: Session = Depends(get_db)):  # for testing will remove later
    text = await file.read()
    text = text.decode("utf-8")

    # PII detect + coref
    pii_entities = pii_service.detect_pii(text)
    resolved = coref_service.resolve_coref(text, pii_entities)

    # Anonymize
    anonymized_text = anonymizer.anonymize_text(user_id, resolved, db)

    # Add to Pinecone (namespace=user_id)
    retriever.add_to_index(user_id, file.filename, anonymized_text)

    return {"status": "indexed", "filename": file.filename}
