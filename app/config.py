import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
import google.generativeai as genai
from app.db.base import Base, engine, SessionLocal

load_dotenv()

# Pinecone
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "legal-saas-index")

# Create index
if PINECONE_INDEX not in pc.list_indexes().names():
    pc.create_index(
        name=PINECONE_INDEX,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",   
            region="us-east-1"      
        ),
    )

# Get a handle to the index
index = pc.Index(PINECONE_INDEX)

# Gemini
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
