import logging

import numpy as np
from fastembed import SparseTextEmbedding, TextEmbedding

from src.core.config import settings

logger = logging.getLogger(__name__)

_dense_model = None
_sparse_model = None


def get_dense_model() -> TextEmbedding:
    global _dense_model
    if _dense_model is None:
        logger.info("Loading dense embedding model: nomic-ai/nomic-embed-text-v1.5")
        _dense_model = TextEmbedding(
            model_name="nomic-ai/nomic-embed-text-v1.5",
            cache_dir=settings.fastembed_cache_path,
        )
    return _dense_model


def get_sparse_model() -> SparseTextEmbedding:
    global _sparse_model
    if _sparse_model is None:
        logger.info("Loading sparse embedding model: Qdrant/bm42-all-minilm-l6-v2-attentions")
        _sparse_model = SparseTextEmbedding(
            model_name="Qdrant/bm42-all-minilm-l6-v2-attentions",
            cache_dir=settings.fastembed_cache_path,
        )
    return _sparse_model


def _encode_and_truncate(texts: list[str], prefix: str) -> np.ndarray:
    """Encodes texts with a Nomic prefix, truncates to embed_dim, and L2-normalizes."""
    prefixed_texts = [f"{prefix}{t}" for t in texts]

    embeddings = np.array(
        list(get_dense_model().embed(prefixed_texts, batch_size=settings.embed_batch_size))
    )

    if settings.embed_dim < 768:
        embeddings = embeddings[:, :settings.embed_dim]

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-12)


def build_embedding_text(chunk: dict) -> str:
    """Builds the textual representation of a chunk for semantic search."""
    parts = []

    if chunk.get("code_type"):
        parts.append(f"type: {chunk['code_type']}")
    if chunk.get("name"):
        parts.append(f"name: {chunk['name']}")
    if chunk.get("parent"):
        parts.append(f"class: {chunk['parent']}")

    metadata = chunk.get("metadata", {})
    if metadata.get("docstring"):
        parts.append(f"docstring: {metadata['docstring']}")
    if metadata.get("signature"):
        parts.append(f"signature: {metadata['signature']}")

    parts.append("code:")
    parts.append(chunk.get("code", ""))

    return "\n".join(parts)


def encode_dual_vectors(chunks: list[dict]) -> list[dict]:
    """Generates dense (Nomic) + sparse (BM42) vectors for hybrid indexing."""
    texts = [build_embedding_text(c) for c in chunks]

    dense_embeddings = _encode_and_truncate(texts, prefix="search_document: ")
    sparse_embeddings = list(
        get_sparse_model().embed(texts, batch_size=settings.embed_batch_size)
    )

    return [
        {
            "dense_vector": dense.tolist(),
            "sparse_vector": {
                "indices": sparse.indices.tolist(),
                "values": sparse.values.tolist(),
            },
        }
        for dense, sparse in zip(dense_embeddings, sparse_embeddings)
    ]


def encode_hybrid_query(query: str) -> dict:
    """Encodes a search query into both dense and sparse formats."""
    dense_query = _encode_and_truncate([query], prefix="search_query: ")
    sparse_query = list(get_sparse_model().query_embed([query]))

    return {
        "dense": dense_query[0].tolist(),
        "sparse": {
            "indices": sparse_query[0].indices.tolist(),
            "values": sparse_query[0].values.tolist(),
        },
    }
