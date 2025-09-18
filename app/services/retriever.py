from typing import List, Dict
from sentence_transformers import SentenceTransformer
from app.config import index

# local embedding model (fast & accurate enough)
_embedder = SentenceTransformer("all-MiniLM-L6-v2")

def _chunk(text: str, max_chars: int = 1200, overlap: int = 200) -> List[str]:
    if not text:
        return []
    text = text[:500_000]  
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks


def upsert_document(user_id: int, doc_id: str, text: str):
    try:
        chunks = _chunk(text)
        vectors = _embedder.encode(chunks, convert_to_numpy=True)
        ns = f"user_{user_id}"
        items = [
            {
                "id": f"{doc_id}:{i}",
                "values": vec.tolist(),
                "metadata": {"text": chunk, "doc_id": doc_id, "chunk": i},
            }
            for i, (chunk, vec) in enumerate(zip(chunks, vectors))
        ]
        print("Starting Pinecone upsert...")
        res = index.upsert(vectors=items, namespace=ns)
        print("Pinecone upsert complete:", res)
    except Exception as e:
        print("Pinecone upsert error:", e)
        raise


def semantic_search(user_id: int, query: str, top_k: int = 6) -> List[Dict]:
    ns = f"user_{user_id}"
    vec = _embedder.encode([query])[0].tolist()
    res = index.query(
        vector=vec, namespace=ns, top_k=top_k, include_metadata=True
    )
    return res["matches"] if "matches" in res else []