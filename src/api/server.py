import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router
from src.core.logger import setup_logging

setup_logging()
logger = logging.getLogger("api_server")

app = FastAPI(title="Codebase RAG API")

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
