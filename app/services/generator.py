import os
import re
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

def _try_extract_answer_deterministically(context: str, question: str) -> str | None:
    """Heuristic: try to extract a short factual answer from context without LLM."""
    if not context or not question:
        return None

    q = question.strip().rstrip("?").strip()
    if not q:
        return None

    ctx = re.sub(r"\s+", " ", context)
    escaped_q = re.escape(q)
    sep = r"\??\s*(?:[:\-–—]\s*)?"
    stop = r"(?=\s*\d+\)|\s*[A-Z]\)|\s*\n|\s{2,}|$)"

    patterns = [
        rf"(?i){escaped_q}{sep}([^\n]+?)\.?\s*{stop}",
        rf"(?i){escaped_q}\?\s*([^\n]+?)\.?\s*{stop}",
    ]
    for pat in patterns:
        m = re.search(pat, ctx)
        if m:
            ans = m.group(1).strip().strip('"\'` ')
            ans = re.split(r"\s{2,}|\s*\d+\)\s*|\s*[A-Z]\)\s*", ans)[0].strip()
            if 1 <= len(ans) <= 120:
                return ans

    for line in context.splitlines():
        if q.lower() in line.lower():
            parts = line.split("?", 1)
            if len(parts) == 2:
                ans = parts[1].strip().strip('"\'` -:')
                if 1 <= len(ans) <= 120:
                    return ans
    return None


def summarize_chunks(chunks: list[str]) -> str:
    """Summarize retrieved chunks into a structured digest."""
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
            model="mistralai/mistral-7b-instruct:free",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )
        raw = response.choices[0].message.content
        if not raw or not raw.strip():
            return "[No summary generated. Model returned empty output.]"
        return raw.strip()

    except Exception as e:
        print("OpenRouter error (summarize):", e)
        return f"[ERROR] {str(e)}"


def generate_answer(context: str, question: str, mode: str = "qna") -> str:
    try:
        if mode.lower().strip() == "summarize":
            prompt = f"""
            You are a legal summarization assistant.

            Task: {question}

            Summarize the following text into a clear, structured digest:
            - Organize by topics or sections
            - Use bullet points
            - Preserve meaning
            - Be concise and faithful

            TEXT:
            {context}
            """
        else:
            prompt = f"""
            You are a precise legal/text assistant.

            CONTEXT:
            {context}

            REQUEST:
            {question}

            INSTRUCTIONS:
            - Find the exact answer strictly from CONTEXT.
            - Return only the short factual answer (no preface, no extras).
            - If not found in CONTEXT, reply exactly: "The context does not contain this information."
            """

        response = client.chat.completions.create(
            model="mistralai/mistral-7b-instruct:free",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )
        content = response.choices[0].message.content
        if not content or not content.strip():
            return "[No answer generated. Model returned empty output.]"
        return content.strip()

    except Exception as e:
        print("OpenRouter error (generate):", e)
        return f"[ERROR] {str(e)}"
