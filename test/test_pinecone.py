from pinecone import Pinecone
import os
from dotenv import load_dotenv

load_dotenv()

pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index("legal-saas-index")

print("Stats:", index.describe_index_stats())
res = index.upsert(vectors=[{"id": "t1", "values": [0.1]*384, "metadata": {"text": "hello"}}])
print("Upsert:", res)
