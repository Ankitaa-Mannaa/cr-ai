from fastapi import APIRouter, UploadFile, Form, Depends, HTTPException
from sqlalchemy.orm import Session
from app.db.database import get_db
from app.models.doc import Document
from app.services.retriever import upsert_document
from langchain_community.document_loaders import TextLoader, PyPDFLoader
import tempfile
import os
import logging

router = APIRouter(prefix="/upload", tags=["upload"])
logger = logging.getLogger(__name__)

@router.post("/")
async def upload_file(
    file: UploadFile,
    user_id: int = Form(...),
    db: Session = Depends(get_db),
):
    if file.content_type not in ("text/plain", "application/pdf"):
        raise HTTPException(status_code=400, detail="Only .txt or .pdf supported")

    logger.info(f"Uploading file: {file.filename} (type={file.content_type})")

    # Save to a temporary file for LangChain loader
    suffix = ".txt" if file.content_type == "text/plain" else ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        # Choose loader based on file type
        if file.content_type == "text/plain":
            loader = TextLoader(tmp_path, encoding="utf-8")
        elif file.content_type == "application/pdf":
            loader = PyPDFLoader(tmp_path)

        # Load and chunk the document
        logger.info("Loading document with LangChain...")
        docs = loader.load()
        logger.info(f"Loaded {len(docs)} pages from document")

        full_text = "\n".join(d.page_content for d in docs)
        logger.info(f"Extracted {len(full_text)} characters of text")

        if not full_text.strip():
            raise HTTPException(status_code=400, detail="No extractable text found in file")

        logger.info("Saving metadata to DB...")
        doc = Document(
            user_id=user_id,
            filename=file.filename,
            mime_type=file.content_type,
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)
        logger.info(f"Document saved to DB with id={doc.id}")

        logger.info("Sending to retriever for embedding + Pinecone upsert...")
        upsert_document(user_id, str(doc.id), full_text)
        logger.info("Upsert complete")

        logger.info(f"File indexed successfully: {file.filename} (doc_id={doc.id})")
        return {"status": "indexed", "doc_id": doc.id, "filename": file.filename}

    finally:
        os.remove(tmp_path)