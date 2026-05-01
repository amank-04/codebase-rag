import os
from dataclasses import dataclass


@dataclass
class Config:
    # External API Keys
    qdrant_url: str = os.getenv("QDRANT_URL") or "NOT SET"
    openai_api_key: str = os.getenv("OPENAI_API_KEY") or "NOT SET"

    # Hyper-Parameters
    chunk_size: int = 30
    chunk_lines: int = 10
    lines_overlap: int = 2
    top_k: int = 30
    rerank_k: int = 25
    final_k: int = 6
    alpha: float = 0.7
