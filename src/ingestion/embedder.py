from FlagEmbedding import FlagModel

from src.core.config import Config

_model = FlagModel(
    "BAAI/bge-small-en-v1.5",
    batch_size=Config.embed_batch_size,
)


def build_embedding_text(chunk: dict) -> str:
    parts = []

    if chunk.get("type"):
        parts.append(f"type: {chunk['type']}")

    if chunk.get("name"):
        parts.append(f"name: {chunk['name']}")

    if chunk.get("parent"):
        parts.append(f"class: {chunk['parent']}")

    parts.append("code:")
    parts.append(chunk["code"])

    return "\n".join(parts)


def build_query_text(query: str) -> str:
    return f"""type: query
intent: find relevant code implementation
focus: functions, classes, logic
query:
{query}
"""


def encode_chunks(chunks: list[dict]):
    texts = [build_embedding_text(c) for c in chunks]
    return _model.encode(texts)


def encode_query(query: str):
    text = build_query_text(query)
    return _model.encode(text)


def encode_single(chunk: dict):
    return _model.encode(build_embedding_text(chunk))
