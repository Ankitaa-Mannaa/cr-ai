from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from app.db.database import get_db
from app.services.retriever import semantic_search
from app.services.generator import generate_answer

router = APIRouter(prefix="/query", tags=["query"])

class QueryIn(BaseModel):
    user_id: int = 1
    query: str
    top_k: int = 6


@router.post("/")
def query_docs(payload: QueryIn, db: Session = Depends(get_db)):
    try:
        # Run semantic search
        matches = semantic_search(payload.user_id, payload.query, top_k=payload.top_k)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Search failed: {str(e)}")
    if not matches:
        return {"answer": "No relevant context found.", "chunks_used": 0}
    try:
        context = "\n\n---\n\n".join(m["metadata"]["text"] for m in matches)
        answer = generate_answer(context, payload.query)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Answer generation failed: {str(e)}")
    return {"answer": answer, "chunks_used": len(matches)}
