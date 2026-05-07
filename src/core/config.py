import os
from dataclasses import dataclass


@dataclass
class Config:
    # External API Keys
    qdrant_url = os.getenv("QDRANT_URL") or "http://localhost:6333"
    qdrant_api_key = os.getenv("QDRANT_API_KEY") or ""
    openai_api_key = os.getenv("OPENAI_API_KEY") or ""

    # internal
    device = "cpu"

    # Hyper-Parameters
    chunk_size = 300
    chunk_lines = 30
    lines_overlap = 6
    retrieval_k = 75
    final_k = 7
    alpha = 0.7
    embed_batch_size = 256

    embed_dim = 384  # BAAI/bge-small-en-v1.5
