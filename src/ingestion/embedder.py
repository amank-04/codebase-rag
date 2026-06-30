from typing import Any

import numpy as np
from fastembed import SparseTextEmbedding, TextEmbedding

from src.core.config import settings
from src.core.logger import get_logger

logger = get_logger(__name__)

_dense_model = None
_sparse_model = None


def get_dense_model() -> TextEmbedding:
    global _dense_model
    if _dense_model is None:
        logger.info("loading_dense_embedding_model", model="nomic-ai/nomic-embed-text-v1.5")
        _dense_model = TextEmbedding(
            model_name="nomic-ai/nomic-embed-text-v1.5",
            cache_dir=settings.fastembed_cache_path,
        )
    return _dense_model


def get_sparse_model() -> SparseTextEmbedding:
    global _sparse_model
    if _sparse_model is None:
        logger.info("loading_sparse_embedding_model", model="Qdrant/bm42-all-minilm-l6-v2-attentions")
        _sparse_model = SparseTextEmbedding(
            model_name="Qdrant/bm42-all-minilm-l6-v2-attentions",
            cache_dir=settings.fastembed_cache_path,
        )
    return _sparse_model


def _encode_and_truncate(texts: list[str], prefix: str) -> np.ndarray:
    prefixed_texts = [f"{prefix}{t}" for t in texts]

    # FastEmbed yields generators, so we list() it
    embeddings = np.array(
        list(get_dense_model().embed(prefixed_texts, batch_size=settings.embed_batch_size))
    )

    if hasattr(settings, "embed_dim") and settings.embed_dim < 768:
        embeddings = embeddings[:, : settings.embed_dim]

    # L2 normalization
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-12)


def build_embedding_text(chunk: dict) -> str:
    """Builds the textual representation of the chunk for semantic search."""
    parts = []

    if chunk.get("code_type"):
        parts.append(f"type: {chunk['code_type']}")

    if chunk.get("name"):
        parts.append(f"name: {chunk['name']}")

    if chunk.get("parent"):
        parts.append(f"class: {chunk['parent']}")

    # --- INJECT RICH METADATA FOR NOMIC TO READ ---
    metadata = chunk.get("metadata", {})

    if metadata.get("docstring"):
        parts.append(f"docstring: {metadata['docstring']}")

    if metadata.get("signature"):
        parts.append(f"signature: {metadata['signature']}")

    parts.append("code:")
    parts.append(chunk.get("code", ""))

    return "\n".join(parts)


def encode_chunks(chunks: list[Any]) -> np.ndarray:
    """Encodes standard chunks for single-vector architectures."""
    texts = [build_embedding_text(c) for c in chunks]
    return _encode_and_truncate(texts, prefix="search_document: ")


def encode_dual_vectors(chunks: list[dict]) -> list[dict]:
    """
    Generates both vectors for the Hybrid setup.
    Returns a list of dicts containing the dense array and sparse indices/values.
    """
    texts = [build_embedding_text(c) for c in chunks]

    # dense vectors (Nomic)
    dense_embeddings = _encode_and_truncate(texts, prefix="search_document: ")

    # sparse vectors (BM42)
    sparse_embeddings = list(
        get_sparse_model().embed(texts, batch_size=settings.embed_batch_size)
    )

    # combine both embeds
    final_vectors = []
    for dense, sparse in zip(dense_embeddings, sparse_embeddings):
        final_vectors.append(
            {
                "dense_vector": dense.tolist(),
                "sparse_vector": {
                    "indices": sparse.indices.tolist(),
                    "values": sparse.values.tolist(),
                },
            }
        )

    return final_vectors


def encode_hybrid_query(query: str) -> dict:
    """Encodes the query into both formats."""
    dense_query = _encode_and_truncate([query], prefix="search_query: ")

    sparse_query = list(get_sparse_model().query_embed([query]))

    return {
        "dense": dense_query[0].tolist(),
        "sparse": {
            "indices": sparse_query[0].indices.tolist(),
            "values": sparse_query[0].values.tolist(),
        },
    }


def encode_query(query: str) -> np.ndarray:
    """Encodes the query"""
    return _encode_and_truncate([query], prefix="search_query: ")


def encode_single(chunk: dict) -> np.ndarray:
    """Helper for encoding a single chunk"""
    text = build_embedding_text(chunk)
    return _encode_and_truncate([text], prefix="search_document: ")
