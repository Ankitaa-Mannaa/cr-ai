# app/services/retriever.py
from typing import List, Dict, Tuple, Optional
from sentence_transformers import SentenceTransformer, CrossEncoder
from app.config import index
from rank_bm25 import BM25Okapi
import numpy as np
import re
import logging
import time

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


_embedder = SentenceTransformer("all-MiniLM-L6-v2")
_reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


_bm25_store: Dict[str, BM25Okapi] = {}

_chunk_store: Dict[str, List[Dict]] = {}


def _clean_text(text: str) -> str:
    """Normalize whitespace and remove control chars."""
    return re.sub(r"\s+", " ", text).strip()


def _chunk(text: str, max_chars: int = 1500, overlap: int = 200) -> List[str]:
    """Split text into overlapping chunks."""
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunks.append(text[start:end])
        start += max_chars - overlap
    return chunks


def _contextualize(doc_id: str, chunk_id: int, chunk: str, full_text: str) -> str:
    """Lightweight contextualization for each chunk."""
    prefix = f"This chunk is from document {doc_id}, chunk {chunk_id}. "
    return prefix + chunk



def upsert_document(user_id: int, doc_id: str, text: str,
                    batch_size: int = 32, retry: int = 3):
    """Embed + upsert document chunks into Pinecone and BM25 index."""
    try:
        ns = f"user_{user_id}"

        chunks = _chunk(text)
        contextualized = [
            _contextualize(doc_id, i, ch, text) for i, ch in enumerate(chunks)
        ]

        # Batch upsert
        batch, count = [], 0
        bm25_corpus = []
        items = []

        for i, (chunk, ctx) in enumerate(zip(chunks, contextualized)):
            batch.append((i, chunk, ctx))
            if len(batch) == batch_size:
                _process_batch(batch, ns, doc_id, retry, items, bm25_corpus)
                count += len(batch)
                batch = []

        if batch:
            _process_batch(batch, ns, doc_id, retry, items, bm25_corpus)
            count += len(batch)

        # BM25 + store contextualized chunks
        _bm25_store[ns] = BM25Okapi(bm25_corpus)
        _chunk_store[ns] = items
        logger.info(f"Finished upserting {count} chunks for doc_id={doc_id}")

    except Exception as e:
        logger.error(f"Pinecone upsert error for doc_id={doc_id}: {e}", exc_info=True)
        raise


def _process_batch(batch: List[Tuple[int, str, str]], ns: str, doc_id: str,
                   retry: int, items: List[Dict], bm25_corpus: List[List[str]]):
    """Helper to embed and upsert one batch of contextualized chunks."""
    for attempt in range(retry):
        try:
            texts = [ctx for _, _, ctx in batch]
            vecs = _embedder.encode(texts, convert_to_numpy=False, batch_size=len(batch))
            vectors = []
            for (i, chunk, ctx), vec in zip(batch, vecs):
                cleaned = _clean_text(ctx)
                vectors.append(
                    {
                        "id": f"{doc_id}:{i}",
                        "values": vec.tolist(),
                        "metadata": {
                            "text": chunk,
                            "contextualized": cleaned,
                            "doc_id": doc_id,
                            "chunk": i,
                        },
                    }
                )
                bm25_corpus.append(cleaned.split())
                items.append(vectors[-1])

            index.upsert(vectors=vectors, namespace=ns)
            logger.info(f"Upserted batch ({len(batch)} chunks) at offset={batch[0][0]}")
            return
        except Exception as e:
            logger.warning(f"Embedding/upsert failed (attempt {attempt+1}/{retry}): {e}")
            time.sleep(2**attempt)
    raise RuntimeError(f"Failed to process batch at offset={batch[0][0]} after {retry} attempts")



def contextual_search(
    user_id: int,
    query: str,
    top_k: int = 8,
    rerank_k: int = 5,
    doc_id: Optional[str] = None,
) -> List[Dict]:
    ns = f"user_{user_id}"
    try:
        logger.info(f"Searching namespace={ns} for query='{query}' (top_k={top_k})")
        vec = _embedder.encode([query])[0].tolist()

        # Normalize doc_id: treat empty/blank as None
        doc_id_norm = doc_id.strip() if isinstance(doc_id, str) else None if doc_id is None else str(doc_id).strip()
        if not doc_id_norm:
            doc_id_norm = None

        # Semantic search (Pinecone)
        pinecone_filter = {"doc_id": {"$eq": doc_id_norm}} if doc_id_norm is not None else None
        res = index.query(
            vector=vec,
            namespace=ns,
            top_k=max(50, top_k * 10),
            include_metadata=True,
            filter=pinecone_filter,
        )
        matches = res.get("matches", [])
        logger.info(f"Pinecone returned {len(matches)} matches (ns={ns}, filtered_by_doc={doc_id_norm is not None})")
        results: Dict[str, Tuple[float, Dict]] = {}
        for m in matches:
            results[m["id"]] = (m["score"], m)

        # BM25 lexical search
        if ns in _bm25_store:
            tokenized_query = query.split()
            scores = _bm25_store[ns].get_scores(tokenized_query)
            chunks = _chunk_store[ns]
            # select top scores in descending order
            ranked_indices = np.argsort(scores)[::-1][: top_k * 5]
            for idx in ranked_indices:
                ch = chunks[idx]
                if doc_id_norm is not None and ch.get("metadata", {}).get("doc_id") != doc_id_norm:
                    continue
                score = float(scores[idx])
                if ch["id"] in results:
                    prev_score, prev_meta = results[ch["id"]]
                    results[ch["id"]] = (prev_score + 2 * score, prev_meta)
                else:
                    results[ch["id"]] = (score, ch)

        # Candidate set
        candidates = [m for _, m in results.values()]
        if not candidates:
            logger.warning("No matches found in hybrid search")
            return []

        # with cross-encoder
        pairs = [(query, c["metadata"]["contextualized"]) for c in candidates]
        scores = _reranker.predict(pairs)
        reranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)

        # top rerank_k
        final = [c for c, _ in reranked[:rerank_k]]
        logger.info(f"Final selected chunks: {len(final)} / {len(candidates)}")
        return final

    except Exception as e:
        logger.error(f"Contextual search error: {e}", exc_info=True)
        raise