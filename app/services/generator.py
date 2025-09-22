import os
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

def generate_answer(context: str, question: str) -> str:
    try:
        prompt = f"""
        You are a factual QA extractor.

        CONTEXT:
        {context}

        QUESTION:
        {question}

        TASK:
        - Search the context for an exact match to the question.
        - If found, return only the short factual answer (e.g. "Study of Joints", "Mumbai").
        - Do not explain, summarize, or add extra words.
        - If the answer is not in the context, reply: "The context does not contain this information."
        """

        response = client.chat.completions.create(
            model="mistral-7b-instruct",   # you can swap with "openai/gpt-4.1-mini", "nous/hermes-2-mixtral-8x7b", etc.
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        print("OpenRouter error:", e)
        return f"[ERROR] {str(e)}"


def summarize_chunks(chunks: list[str]) -> str:
    try:
        joined = "\n\n".join(chunks)
        prompt = f"""
        You are a legal summarization assistant.

        Summarize the following legal text into a clear, structured digest that captures all key points.
        The text may include agreements, contracts, policies, disclaimers, obligations, or dispute procedures.

        Requirements:
        - Organize by topics or sections when possible (e.g., **User Obligations**, **Payments**, **Dispute Resolution**).
        - Use bullet points for clarity under each heading.
        - Keep legal meaning intact while making it concise and readable.
        - If information is missing or incomplete, note it.

        TEXT:
        {joined}
        """

        response = client.chat.completions.create(
            model="mistral-7b-instruct",   
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        print("OpenRouter error:", e)
        return f"[ERROR] {str(e)}"
