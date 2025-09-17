from fastapi import APIRouter, Depends
from app.services import anonymizer, retriever, generator
from app.dependencies import get_current_user
from app.db.database import get_db
from sqlalchemy.orm import Session

router = APIRouter()

@router.post("/")
#def query_docs(query: str, user_id: int = Depends(get_current_user)):
def query_docs(query: str, user_id: int = 1, db: Session = Depends(get_db)): # for testing will remove later
    anonymized_q = anonymizer.anonymize_text(user_id, query, db)
    docs = retriever.query_index(user_id, anonymized_q)
    context = " ".join(docs)
    prompt = f"Context:\n{context}\n\nQuestion: {anonymized_q}"
    answer = generator.generate_response(prompt)
    return {"answer": answer, "context_used": docs}
