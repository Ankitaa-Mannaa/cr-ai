from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session
from app.db.database import get_db
from app.services.retriever import semantic_search
from app.services.generator import generate_answer

router = APIRouter(prefix="/query", tags=["query"])

class QueryIn(BaseModel):
    user_id: int
    query: str
    top_k: int = 6

@router.post("/")
def query_docs(payload: QueryIn, db: Session = Depends(get_db)):
    matches = semantic_search(payload.user_id, payload.query, top_k=payload.top_k)
    context = "\n\n---\n\n".join(m["metadata"]["text"] for m in matches)
    answer = generate_answer(context, payload.query)
    return {"answer": answer, "chunks_used": len(matches)}