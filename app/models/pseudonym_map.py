from sqlalchemy import Column, Integer, String, ForeignKey
from app.db.base import Base

class PseudonymMap(Base):
    __tablename__ = "pseudonym_map"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, index=True)
    real_value = Column(String, nullable=False)
    pseudo_value = Column(String, nullable=False, unique=True)
