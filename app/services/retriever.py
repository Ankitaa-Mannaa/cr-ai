from typing import List, Dict
from sentence_transformers import SentenceTransformer, CrossEncoder
from app.config import index
import logging
import time

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


_embedder = SentenceTransformer("all-MiniLM-L6-v2")
_reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def _chunk(text: str, max_chars: int = 700, overlap: int = 150) -> List[str]:
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunks.append(text[start:end])
        start = max(0, end - overlap)
    logger.debug(f"Chunked text into {len(chunks)} segments")
    return chunks


def upsert_document(user_id: int, doc_id: str, text: str, batch_size: int = 32, retry: int = 3):
    try:
        chunks = _chunk(text)
        ns = f"user_{user_id}"
        vectors = []

        logger.info(f"Embedding {len(chunks)} chunks for doc_id={doc_id}")

        # Encode in batches with retry logic
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i+batch_size]
            for attempt in range(retry):
                try:
                    vecs = _embedder.encode(batch, convert_to_numpy=False, batch_size=batch_size)
                    vectors.extend(vecs)
                    break
                except Exception as e:
                    logger.warning(f"Embedding batch {i//batch_size} failed (attempt {attempt+1}): {e}")
                    time.sleep(2**attempt)
            else:
                raise RuntimeError(f"Failed to embed batch {i//batch_size} after {retry} attempts")

        items = [
            {
                "id": f"{doc_id}:{i}",
                "values": vec.tolist(),
                "metadata": {"text": chunk, "doc_id": doc_id, "chunk": i},
            }
            for i, (chunk, vec) in enumerate(zip(chunks, vectors))
        ]

        logger.info(f"Upserting {len(items)} vectors to Pinecone (namespace={ns})")
        res = index.upsert(records=items, namespace=ns)
        logger.debug(f"Pinecone upsert response: {res}")
        return res
    except Exception as e:
        logger.error(f"Pinecone upsert error for doc_id={doc_id}: {e}", exc_info=True)
        raise


def semantic_search(
    user_id: int,
    query: str,
    top_k: int = 6,
    rerank_k: int = 6,
    max_context_chars: int = 4000
) -> List[Dict]:
    ns = f"user_{user_id}"

    try:
        logger.info(f"Searching namespace={ns} for query='{query}' (top_k={top_k})")
        vec = _embedder.encode([query])[0].tolist()

        res = index.query(
            vector=vec, namespace=ns, top_k=top_k * 2, include_metadata=True
        )
        matches = res.get("matches", [])
        logger.debug(f"Initial Pinecone matches: {len(matches)}")

        if not matches:
            logger.warning("No matches found in Pinecone")
            return []

        # Rerank with cross-encoder
        pairs = [(query, m["metadata"]["text"]) for m in matches]
        scores = _reranker.predict(pairs)
        reranked = sorted(zip(matches, scores), key=lambda x: x[1], reverse=True)
        logger.debug("Reranking complete")

        # Select top rerank_k
        reranked = [m for m, _ in reranked[:rerank_k]]

        # Trim context length
        selected, total_len = [], 0
        for m in reranked:
            chunk = m["metadata"]["text"]
            if total_len + len(chunk) > max_context_chars:
                break
            selected.append(m)
            total_len += len(chunk)

        logger.info(f"Final selected chunks: {len(selected)} / {len(reranked)}")
        return selected

    except Exception as e:
        logger.error(f"Semantic search error: {e}", exc_info=True)
        raise