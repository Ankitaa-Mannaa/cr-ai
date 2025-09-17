from app.db.repositories import pseudonym_repo
from sqlalchemy.orm import Session

def anonymize_text(user_id: int, text: str, db: Session):
    words = text.split()
    output = []
    for w in words:
        if "@" in w:
            pseudo = pseudonym_repo.get_or_create(user_id, w, db=db)
            output.append(pseudo.pseudo_value)   # use pseudo_value
        else:
            output.append(w)
    return " ".join(output)

def deanonymize_text(user_id: int, text: str, db: Session):
    words = text.split()
    output = []
    for w in words:
        real = pseudonym_repo.lookup(user_id, w, db=db)
        output.append(real if real else w)
    return " ".join(output)
