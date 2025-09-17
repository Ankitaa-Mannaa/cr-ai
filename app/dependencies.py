from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer
from jose import jwt

security = HTTPBearer()
SECRET_KEY = "secret"
ALGORITHM = "HS256"

def get_current_user(token: str = Depends(security)):
    try:
        payload = jwt.decode(token.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        return payload.get("user_id")
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")
