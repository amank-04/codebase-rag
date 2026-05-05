import os
from dataclasses import dataclass


@dataclass
class Config:
    # External API Keys
    qdrant_url: str = os.getenv("QDRANT_URL") or "http://localhost:6333"
    qdrant_api_key: str = os.getenv("QDRANT_API_KEY") or "Not Set"
    openai_api_key: str = os.getenv("OPENAI_API_KEY") or "NOT SET"

    # Hyper-Parameters
    chunk_size: int = 300
    chunk_lines: int = 30
    lines_overlap: int = 6
    top_k: int = 30
    rerank_k: int = 25
    final_k: int = 6
    alpha: float = 0.7
    embed_batch_size: int = 256

    embed_dim: int = 384  # BAAI/bge-small-en-v1.5
