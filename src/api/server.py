from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router

app = FastAPI(
    title="Codebase RAG API",
    description="A local-first AIOps pipeline for querying codebase architecture.",
    version="1.0.0",
)

# Allow frontend frameworks
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api")


@app.get("/healthz")
async def health_check():
    return {"status": "ok", "engine": "online"}
