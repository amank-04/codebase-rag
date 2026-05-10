import os
from dataclasses import dataclass


@dataclass
class Config:
    # External API Keys
    qdrant_url = os.getenv("QDRANT_URL") or "http://localhost:6333"
    qdrant_api_key = os.getenv("QDRANT_API_KEY") or ""
    openai_api_key = os.getenv("OPENAI_API_KEY") or ""

    # Internal
    device = "cpu"

    # Hyper-Parameters for Hybrid Search
    prefetch_limit = 40
    final_k = 7

    # Embedding Parameters
    embed_batch_size = 32
    embed_dim = 256
