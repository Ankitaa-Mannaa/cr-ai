from fastapi import FastAPI
from app.db.database import Base, engine
from app.routers import upload_routes, query_routes

app = FastAPI(title="RAG Backend")

Base.metadata.create_all(bind=engine)

# Routers
app.include_router(upload_routes.router)
app.include_router(query_routes.router)

@app.get("/")
def root():
    return {"ok": True}
