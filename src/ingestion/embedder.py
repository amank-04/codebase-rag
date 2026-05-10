import numpy as np
from fastembed import SparseTextEmbedding
from sentence_transformers import SentenceTransformer

from src.core.config import Config
from src.core.logger import get_logger

logger = get_logger(__name__)

# --- 1. The Dense Model (Semantic Intent) ---
_dense_model = SentenceTransformer(
    "nomic-ai/nomic-embed-text-v1.5",
    trust_remote_code=True,
)

# --- 2. The Sparse Model (BM42 Keyword Matching) ---
_sparse_model = SparseTextEmbedding(
    model_name="Qdrant/bm42-all-minilm-l6-v2-attentions"
)


def _encode_and_truncate(texts: list[str], prefix: str) -> np.ndarray:
    """
    Core encoding loop that applies Nomic's task prefixes and
    performs Matryoshka truncation if needed.
    """
    prefixed_texts = [f"{prefix}{t}" for t in texts]

    # Generate base 768-dimension embeddings
    embeddings = _dense_model.encode(
        prefixed_texts,
        batch_size=Config.embed_batch_size,
        normalize_embeddings=False,  # normalization handle after truncation
    )

    # Matryoshka Truncation: Slice down to configured dimensions (e.g., 256)
    if hasattr(Config, "embed_dim") and Config.embed_dim < 768:
        embeddings = embeddings[:, : Config.embed_dim]

    # L2 Normalize the final vectors (Required for Cosine Similarity)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-12)

    return embeddings


def build_embedding_text(chunk: dict) -> str:
    """Builds the textual representation of the chunk for semantic search."""
    parts = []

    if chunk.get("type"):
        parts.append(f"type: {chunk['type']}")

    if chunk.get("name"):
        parts.append(f"name: {chunk['name']}")

    if chunk.get("parent"):
        parts.append(f"class: {chunk['parent']}")

    # --- NEW: INJECT RICH METADATA FOR NOMIC TO READ ---
    metadata = chunk.get("metadata", {})

    if metadata.get("docstring"):
        parts.append(f"docstring: {metadata['docstring']}")

    if metadata.get("signature"):
        parts.append(f"signature: {metadata['signature']}")
    # ---------------------------------------------------

    parts.append("code:")
    parts.append(chunk.get("code", ""))

    return "\n".join(parts)


def encode_chunks(chunks: list[dict]) -> np.ndarray:
    """Encodes standard chunks for single-vector architectures."""
    texts = [build_embedding_text(c) for c in chunks]
    return _encode_and_truncate(texts, prefix="search_document: ")


def encode_dual_vectors(chunks: list[dict]) -> list[dict]:
    """
    Generates both vectors for the Qdrant Hybrid setup.
    Returns a list of dicts containing the dense array and sparse indices/values.
    """
    texts = [build_embedding_text(c) for c in chunks]

    # Generate Dense Vectors (Nomic)
    dense_embeddings = _encode_and_truncate(texts, prefix="search_document: ")

    # Generate Sparse Vectors (BM42)
    sparse_embeddings = list(
        _sparse_model.embed(texts, batch_size=Config.embed_batch_size)
    )

    # Combine them for the Qdrant payload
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
    """Encodes the user's natural language search into both formats."""
    # Dense Query
    dense_query = _encode_and_truncate([query], prefix="search_query: ")

    # Sparse Query (BM42)
    sparse_query = list(_sparse_model.query_embed([query]))

    return {
        "dense": dense_query[0].tolist(),
        "sparse": {
            "indices": sparse_query[0].indices.tolist(),
            "values": sparse_query[0].values.tolist(),
        },
    }


def encode_query(query: str) -> np.ndarray:
    """Encodes the user's natural language search."""
    return _encode_and_truncate([query], prefix="search_query: ")


def encode_single(chunk: dict) -> np.ndarray:
    """Helper for encoding a single chunk on the fly."""
    text = build_embedding_text(chunk)
    return _encode_and_truncate([text], prefix="search_document: ")
