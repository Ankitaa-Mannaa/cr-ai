from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from app.db.database import get_db
from app.services.generator import generate_answer
from app.services.retriever import contextual_search as semantic_search
from app.services.generator import summarize_chunks

router = APIRouter(prefix="/query", tags=["query"])

class QueryIn(BaseModel):
    user_id: int
    query: str
    top_k: int = 20
    doc_id: str | None = None
    mode: str = "qna"  # "qna" or "summarize"


@router.post("/")
def query_docs(payload: QueryIn, db: Session = Depends(get_db)):
    try:
        # Normalize doc_id: treat empty strings as None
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

        for m in matches:
            src_doc = m["metadata"].get("doc_id")
            print(
                "Retrieved chunk preview:",
                f"doc_id={src_doc}",
                m["metadata"].get("contextualized", "")[:200],
            )
        chunks = [m["metadata"]["contextualized"] for m in top_matches]

        # Build digest once
        if len("".join(chunks)) < 2000:
            digest = "\n".join(chunks)
        else:
            digest = "\n".join(chunks)[:4000]

        # Route by explicit mode 
        mode = (payload.mode or "qna").lower().strip()
        if mode == "summarize":
            answer = summarize_chunks(chunks)
        else:
            answer = generate_answer(digest, payload.query)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Answer generation failed: {str(e)}")
    return {"answer": answer, "chunks_used": len(matches)}