from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    fastembed_cache_path: str = "./data/model_cache"

    # --- External Provider API Keys ---
    anthropic_api_key: str | None = None
    google_api_key: str | None = None
    openai_api_key: str | None = None
    github_webhook_secret: str | None = None

    # --- Local Fallback ---
    ollama_model: str = "qwen2.5-coder:3b"

    device: str = "cpu"
    prefetch_limit: int = 40
    embed_batch_size: int = 32
    embed_dim: int = 256
    context_size: int = 8192

    is_production: bool = True

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Config()
