from dataclasses import dataclass
import os

@dataclass
class Settings():
    qdrant_url: str = os.getenv("QDRANT_URL") or "NOT SET"
    tok_k_retrieval: int = 5
    openai_api_key: str = os.getenv("OPENAI_API_KEY") or "NOT SET"
