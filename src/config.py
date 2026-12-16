from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # --- Storage / Qdrant ---
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    collection_name: str = "codebase"
    fastembed_cache_path: str = "./data/model_cache"

    # --- External Provider API Keys (Claude -> GPT -> Gemini -> Ollama) ---
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    google_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"

    # --- Local Fallback (Ollama) ---
    ollama_model: str = "qwen2.5-coder:3b"
    ollama_host: str = "http://localhost:11434"

    # --- Retrieval & Embeddings ---
    embed_dim: int = 256
    embed_batch_size: int = 32
    prefetch_limit: int = 40
    retrieve_limit: int = 20
    dense_score_threshold: float = 0.55
    sparse_score_threshold: float = 0.15
    max_context_chars: int = 24000

    # --- Chunking & Ingestion ---
    chunk_size: int = 1500
    chunk_overlap: int = 200
    max_file_size_mb: float = 1.5
    pull_updates: bool = False
    llm_timeout_seconds: int = 180
    git_timeout_seconds: int = 120
    log_level: str = "INFO"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
