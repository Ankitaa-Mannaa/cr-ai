from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from app.db.database import get_db
from app.services.retriever import contextual_search as semantic_search
from app.services.generator import generate_answer, summarize_chunks

router = APIRouter(prefix="/query", tags=["query"])

class QueryIn(BaseModel):
    user_id: int
    query: str
    top_k: int = 20
    doc_id: str | None = None
    mode: str = "qna" 


@router.post("/")
def query_docs(payload: QueryIn, db: Session = Depends(get_db)):
    try:
        doc_id = (payload.doc_id or "").strip() or None
        matches = semantic_search(
            payload.user_id,
            payload.query,
            top_k=payload.top_k,
            doc_id=doc_id,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Search failed: {str(e)}")

    if not matches:
        return {"answer": "No relevant context found.", "chunks_used": 0}

    try:
        top_matches = matches[:5]
        chunks = [m["metadata"]["contextualized"] for m in top_matches]
        digest = "\n".join(chunks)[:4000]

        # pass digest and mode directly to generate_answer
        answer = generate_answer(digest, payload.query, mode=payload.mode)

    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Answer generation failed: {str(e)}")

    return {"answer": answer, "chunks_used": len(matches)}
