from typing import List, Dict, Generator
from sentence_transformers import SentenceTransformer, CrossEncoder
from app.config import index
import logging
import time

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Embedding + reranking models
_embedder = SentenceTransformer("all-MiniLM-L6-v2")
_reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def _chunk(text: str, max_chars: int = 1500, overlap: int = 200):
    """Proper chunking without infinite overlaps."""
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunks.append(text[start:end])
        start += max_chars - overlap   
    return chunks



def upsert_document(user_id: int, doc_id: str, text: str,
                    batch_size: int = 32, retry: int = 3):
    try:
        ns = f"user_{user_id}"

        # Create a generator of chunks
        chunk_gen = _chunk(text)

        # Buffer batches manually to avoid giant lists
        batch, count, total_chunks = [], 0, 0
        for chunk in chunk_gen:
            batch.append(chunk)
            if len(batch) == batch_size:
                _process_batch(batch, ns, doc_id, count, retry)
                count += len(batch)
                batch = []
            total_chunks += 1

        # Process leftover batch
        if batch:
            _process_batch(batch, ns, doc_id, count, retry)
            count += len(batch)

        logger.info(f"Finished upserting {total_chunks} chunks for doc_id={doc_id}")

    except Exception as e:
        logger.error(f"Pinecone upsert error for doc_id={doc_id}: {e}", exc_info=True)
        raise


def _process_batch(batch: List[str], ns: str, doc_id: str, offset: int, retry: int):
    """Helper to embed and upsert one batch of chunks."""
    for attempt in range(retry):
        try:
            vecs = _embedder.encode(batch, convert_to_numpy=False, batch_size=len(batch))
            items = [
                {
                    "id": f"{doc_id}:{offset+j}",
                    "values": vec.tolist(),
                    "metadata": {"text": chunk, "doc_id": doc_id, "chunk": offset+j},
                }
                for j, (chunk, vec) in enumerate(zip(batch, vecs))
            ]
            index.upsert(vectors=items, namespace=ns)
            logger.info(f"Upserted batch ({len(batch)} chunks) at offset={offset}")
            return
        except Exception as e:
            logger.warning(f"Embedding/upsert failed (attempt {attempt+1}/{retry}): {e}")
            time.sleep(2**attempt)
    raise RuntimeError(f"Failed to process batch at offset={offset} after {retry} attempts")


def semantic_search(
    user_id: int,
    query: str,
    top_k: int = 12,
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
