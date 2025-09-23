import os
import re
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

def _try_extract_answer_deterministically(context: str, question: str) -> str | None:
    """Try to extract a short factual answer from context without an LLM.

    Heuristics:
    - Find a line or span containing the question (case-insensitive, ignoring trailing '?').
    - Return the text immediately following the question up to the next newline or numbered item.
    - Trim quotes and extra punctuation; keep the answer short if plausible.
    """
    if not context or not question:
        return None

    q = question.strip().rstrip("?").strip()
    if not q:
        return None

    # Normalize whitespace for easier matching
    ctx = re.sub(r"\s+", " ", context)

    # Build patterns
    escaped_q = re.escape(q)
    # Common separators after a question
    sep = r"\??\s*(?:[:\-–—]\s*)?"
    # Stop at next numbered list marker or sentence boundary
    stop = r"(?=\s*\d+\)|\s*[A-Z]\)|\s*\n|\s{2,}|$)"

    # direct question followed by answer on same line/span
    patterns = [
        rf"(?i){escaped_q}{sep}([^\n]+?)\.?\s*{stop}",
        # Question mark then answer
        rf"(?i){escaped_q}\?\s*([^\n]+?)\.?\s*{stop}",
    ]

    for pat in patterns:
        m = re.search(pat, ctx)
        if m:
            ans = m.group(1).strip().strip('"\'\' `')
            # Post-trim at common delimiters
            ans = re.split(r"\s{2,}|\s*\d+\)\s*|\s*[A-Z]\)\s*", ans)[0].strip()
            if 1 <= len(ans) <= 120:
                return ans

    # Line-based fallback: find line containing question and take text after '?'
    for line in context.splitlines():
        if q.lower() in line.lower():
            parts = line.split("?", 1)
            if len(parts) == 2:
                ans = parts[1].strip().strip('"\'\'` -:')
                if 1 <= len(ans) <= 120:
                    return ans
    return None


def generate_answer(context: str, question: str) -> str:
    try:
        prompt = f"""
        You are a precise legal/text assistant.

        CONTEXT:
        {context}

        REQUEST:
        {question}

        INSTRUCTIONS:
        - If REQUEST is a question (QnA):
        - Find the exact answer strictly from CONTEXT.
        - Return only the short factual answer (no preface, no extras).
        - If not found in CONTEXT, reply exactly: "The context does not contain this information."

        - If REQUEST asks for a summary (legal or general):
        - Produce a clear, structured summary of CONTEXT.
        - Use headings and bullet points (e.g., "User Obligations", "Payments", "Dispute Resolution").
        - Preserve legal meaning; be concise and faithful.
        - Note any gaps or missing information.

        POLICY:
        - Use only the provided CONTEXT; do not invent facts.
        - Keep responses compact and directly useful.
        """
        response = client.chat.completions.create(
            model="mistralai/mistral-7b-instruct:free",  
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )

        return (response.choices[0].message.content or "").strip()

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
            model="mistralai/mistral-7b-instruct:free",   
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