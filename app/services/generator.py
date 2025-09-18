import google.generativeai as genai

def generate_answer(context: str, question: str) -> str:
    model = genai.GenerativeModel("gemini-1.5-flash") 
    prompt = f"Use the context to answer.\n\nCONTEXT:\n{context}\n\nQUESTION:\n{question}"
    resp = model.generate_content(prompt)
    return resp.text
