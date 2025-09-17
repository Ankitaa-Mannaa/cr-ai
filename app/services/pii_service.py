import re

# Simplified: detects emails + names (extend with Presidio/Spacy)
def detect_pii(text: str):
    emails = re.findall(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+", text)
    return {"emails": emails}
