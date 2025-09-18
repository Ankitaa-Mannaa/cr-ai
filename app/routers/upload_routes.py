from fastapi import APIRouter, UploadFile, Form, Depends, HTTPException
from sqlalchemy.orm import Session
from app.db.database import get_db
from app.models.doc import Document
from app.services.retriever import upsert_document

router = APIRouter(prefix="/upload", tags=["upload"])

@router.post("/")
async def upload_file(
    file: UploadFile,
    user_id: int = Form(1),
    db: Session = Depends(get_db),
):
    if file.content_type not in ("text/plain", "application/pdf"):
        # support .txt for now, pdf later
        raise HTTPException(status_code=400, detail="Only text/plain or pdf supported")

    print("Reading file...")
    raw = await file.read()
    print("Read done")

    text = raw.decode("utf-8", errors="ignore")
    print("Decoded done")

    doc = Document(user_id=user_id, filename=file.filename,
                mime_type=file.content_type, content=text)
    db.add(doc); db.commit(); db.refresh(doc)
    print("Saved to DB")

    upsert_document(user_id, str(doc.id), text)
    print("Upsert done")

    return {"status": "indexed", "doc_id": doc.id, "filename": file.filename}
