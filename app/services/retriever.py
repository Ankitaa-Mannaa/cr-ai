from sentence_transformers import SentenceTransformer
from app.config import index

embedder = SentenceTransformer("all-MiniLM-L6-v2")

def add_to_index(user_id: int, doc_id: str, text: str):
    vector = embedder.encode(text).tolist()
    namespace = f"user_{user_id}"
    index.upsert([(doc_id, vector, {"text": text})], namespace=namespace)

def query_index(user_id: int, query: str, top_k=5):
    vector = embedder.encode(query).tolist()
    namespace = f"user_{user_id}"
    results = index.query(vector=vector, top_k=top_k, include_metadata=True, namespace=namespace)
    return [match["metadata"]["text"] for match in results["matches"]]
