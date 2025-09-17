from fastapi import FastAPI
from app.routers import upload_routes, query_routes, reveal_routes

app = FastAPI(title="Legal SaaS AI")

# Register routers
app.include_router(upload_routes.router, prefix="/upload", tags=["Upload"])
app.include_router(query_routes.router, prefix="/ask", tags=["Query"])
app.include_router(reveal_routes.router, prefix="/reveal", tags=["Reveal"])
