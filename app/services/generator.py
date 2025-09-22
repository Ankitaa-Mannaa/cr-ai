import google.generativeai as genai

def generate_answer(context: str, question: str) -> str:
    model = genai.GenerativeModel("gemini-1.5-flash") 
    prompt = f"""
    You are a legal assistant. Use only the provided context to answer the user’s question.

    CONTEXT:
    {context}

    QUESTION:
    {question}

    GUIDELINES:
    - If the context is long, summarize only the relevant parts.
    - Structure the answer with headings or bullet points.
    - If the context does not contain the answer, say clearly: "The context does not contain information about this."
    """
    
    resp = model.generate_content(prompt)
    return resp.text