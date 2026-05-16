from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    openai_api_key: str = ""
    ollama_model: str = "qwen2.5-coder:3b"

    device: str = "cpu"
    prefetch_limit: int = 40
    embed_batch_size: int = 32
    embed_dim: int = 256
    context_size: int = 8192

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Config()
