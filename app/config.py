import os
from dotenv import load_dotenv
from pinecone import Pinecone
import google.generativeai as genai

load_dotenv()

# Pinecone setup
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
PINECONE_INDEX = os.getenv("PINECONE_INDEX")
if not PINECONE_INDEX:
    raise ValueError("PINECONE_INDEX must be set in .env")

index = pc.Index(PINECONE_INDEX)

# Gemini AI setup
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
