"""
Vector database client, FastEmbed model checks, and relevance-gated hybrid search.
"""

import atexit
import logging
from pathlib import Path
import shutil
import uuid
import warnings

import numpy as np
from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from src.config import settings

logger = logging.getLogger(__name__)

COLLECTION_NAME = settings.collection_name
DENSE_MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"
SPARSE_MODEL_NAME = "Qdrant/bm42-all-minilm-l6-v2-attentions"

_client: QdrantClient | None = None
_dense_model: TextEmbedding | None = None
_sparse_model: SparseTextEmbedding | None = None


def _ensure_collection_internal(c: QdrantClient, col_name: str) -> None:
    """Creates collection with hybrid vector configs and payload indexes."""
    if c.collection_exists(col_name):
        return

    logger.info("Creating Qdrant collection: %s", col_name)
    c.create_collection(
        collection_name=col_name,
        vectors_config={
            "dense_vector": models.VectorParams(
                size=settings.embed_dim,
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "sparse_vector": models.SparseVectorParams()
        },
    )

    for field in ("repo_name", "file_path"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            try:
                c.create_payload_index(
                    collection_name=col_name,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"[QDRANT] Failed creating payload index '{field}' on '{col_name}': {exc}"
                ) from exc


def get_qdrant_client() -> QdrantClient:
    """Returns the single process-wide QdrantClient instance."""
    global _client
    if _client is None:
        if not settings.qdrant_url:
            raise RuntimeError("[QDRANT] QDRANT_URL is not set (e.g. http://localhost:6333 or your Qdrant Cloud URL).")
        _client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
        _ensure_collection_internal(_client, COLLECTION_NAME)
    return _client


def _close_client() -> None:
    global _client
    if _client is not None:
        try:
            _client.close()
        except Exception:
            pass
        _client = None


atexit.register(_close_client)


def ensure_collection(col_name: str = COLLECTION_NAME) -> None:
    """Ensures the target Qdrant collection exists."""
    _ensure_collection_internal(get_qdrant_client(), col_name)


def _purge_incomplete_cache(cache_dir: str) -> None:
    """Removes dangling .incomplete blobs from FastEmbed cache before retry."""
    cache_path = Path(cache_dir)
    if not cache_path.exists():
        return
    for inc in cache_path.glob("models--*/blobs/*.incomplete"):
        inc.unlink(missing_ok=True)


def _load_or_pull_model(cls, model_name: str):
    cache = settings.fastembed_cache_path
    Path(cache).mkdir(parents=True, exist_ok=True)
    try:
        model = cls(model_name=model_name, cache_dir=cache, local_files_only=True)
        print(f"  [CACHED]  {model_name}")
        return model
    except Exception:
        print(f"  [PULLING] {model_name} -> {cache}")
        _purge_incomplete_cache(cache)
        try:
            return cls(model_name=model_name, cache_dir=cache)
        except Exception as exc:
            # Clean broken snapshot folder once and retry download
            for folder in Path(cache).glob("models--*"):
                if any(folder.glob("blobs/*.incomplete")):
                    shutil.rmtree(folder, ignore_errors=True)
            try:
                return cls(model_name=model_name, cache_dir=cache)
            except Exception as retry_exc:
                raise RuntimeError(
                    f"[MODELS] Failed to load or pull '{model_name}': {retry_exc}"
                ) from exc


def ensure_embed_models() -> None:
    """Checks local FastEmbed cache and pulls missing dense/sparse models up front."""
    global _dense_model, _sparse_model
    if _dense_model is None:
        _dense_model = _load_or_pull_model(TextEmbedding, DENSE_MODEL_NAME)
    if _sparse_model is None:
        _sparse_model = _load_or_pull_model(SparseTextEmbedding, SPARSE_MODEL_NAME)


def get_dense_model() -> TextEmbedding:
    """Returns the cached Nomic dense embedding model."""
    global _dense_model
    if _dense_model is None:
        _dense_model = _load_or_pull_model(TextEmbedding, DENSE_MODEL_NAME)
    return _dense_model


def get_sparse_model() -> SparseTextEmbedding:
    """Returns the cached BM42 sparse embedding model."""
    global _sparse_model
    if _sparse_model is None:
        _sparse_model = _load_or_pull_model(SparseTextEmbedding, SPARSE_MODEL_NAME)
    return _sparse_model


def build_embedding_text(chunk: dict) -> str:
    """Formats chunk metadata and code into embedding input text."""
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


def _encode_and_truncate(texts: list[str], prefix: str) -> np.ndarray:
    prefixed = [f"{prefix}{t}" for t in texts]
    embeddings = np.array(
        list(get_dense_model().embed(prefixed, batch_size=settings.embed_batch_size))
    )
    if settings.embed_dim < embeddings.shape[1]:
        embeddings = embeddings[:, :settings.embed_dim]
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, 1e-12)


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
    """Encodes a search query into dense and sparse vectors."""
    dense_query = _encode_and_truncate([query], prefix="search_query: ")
    sparse_query = list(get_sparse_model().query_embed([query]))
    return {
        "dense": dense_query[0].tolist(),
        "sparse": {
            "indices": sparse_query[0].indices.tolist(),
            "values": sparse_query[0].values.tolist(),
        },
    }


def add_points_to_db(
    points: list[tuple[list[float], dict, dict]],
    collection_name: str = COLLECTION_NAME,
    batch_size: int = 64,
) -> None:
    """Upserts hybrid vector points into Qdrant."""
    if not points:
        return
    c = get_qdrant_client()
    ensure_collection(collection_name)

    records = [
        models.PointStruct(
            id=data.get("id", uuid.uuid4().hex),
            vector={
                "dense_vector": dense,
                "sparse_vector": models.SparseVector(
                    indices=[int(i) for i in sparse["indices"]],
                    values=sparse["values"],
                ),
            },
            payload=data,
        )
        for dense, sparse, data in points
    ]
    try:
        c.upload_points(collection_name=collection_name, points=records, batch_size=batch_size)
    except Exception as exc:
        raise RuntimeError(f"[QDRANT:upsert] Failed uploading {len(records)} point(s): {exc}") from exc


def retrieve_hybrid(
    query: str,
    repo_name: str,
    limit: int = settings.retrieve_limit,
    collection_name: str | None = None,
) -> list[models.ScoredPoint]:
    """Executes relevance-gated hybrid search (dense + sparse RRF fusion)."""
    c = get_qdrant_client()
    target_col = collection_name or COLLECTION_NAME
    if not c.collection_exists(target_col):
        return []

    try:
        vectors = encode_hybrid_query(query)
        repo_filter = models.Filter(
            must=[models.FieldCondition(key="repo_name", match=models.MatchValue(value=repo_name))]
        )

        # Gate each prefetch by similarity/BM42 score so off-topic queries don't slip through rank-based RRF
        return c.query_points(
            collection_name=target_col,
            prefetch=[
                models.Prefetch(
                    query=vectors["dense"],
                    using="dense_vector",
                    filter=repo_filter,
                    score_threshold=settings.dense_score_threshold,
                    limit=settings.prefetch_limit,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=vectors["sparse"]["indices"],
                        values=vectors["sparse"]["values"],
                    ),
                    using="sparse_vector",
                    filter=repo_filter,
                    score_threshold=settings.sparse_score_threshold,
                    limit=settings.prefetch_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        ).points
    except Exception as exc:
        raise RuntimeError(f"[RETRIEVE] Hybrid search failed for repo '{repo_name}': {exc}") from exc


def consolidate_results(results: list) -> list[dict]:
    """Merges snippets per file by line number, dropping nested duplicate spans."""
    merged: dict[str, dict] = {}

    for res in results:
        payload = res.payload or {}
        file_path = payload.get("file_path", "Unknown File")

        if file_path not in merged:
            merged[file_path] = {
                "score": res.score,
                "file_path": file_path,
                "components": [],
                "snippets": [],
            }
        else:
            merged[file_path]["score"] = max(merged[file_path]["score"], res.score)

        code_type = payload.get("code_type") or payload.get("type") or "chunk"
        name = payload.get("name", "")
        if name:
            merged[file_path]["components"].append(f"{code_type}: {name}")

        metadata = payload.get("metadata", {})
        line_from = metadata.get("line_from", 0)
        line_to = metadata.get("line_to", 0)

        header = f"// --- {code_type.upper()}: {name} ---"
        if metadata.get("signature"):
            header += f"\n// Signature: {metadata['signature']}"
        if metadata.get("docstring"):
            header += f"\n// Docs: {metadata['docstring']}"

        merged[file_path]["snippets"].append(
            (line_from, line_to, f"{header}\n{payload.get('code', '')}")
        )

    consolidated: list[dict] = []
    for data in merged.values():
        kept: list[tuple[int, int, str]] = []
        for line_from, line_to, text in sorted(
            data["snippets"], key=lambda s: (s[0], -s[1])
        ):
            if line_from > 0 and line_to > 0 and any(
                kept_from <= line_from and line_to <= kept_to
                for kept_from, kept_to, _ in kept
                if kept_from > 0 and kept_to > 0
            ):
                continue
            kept.append((line_from, line_to, text))

        consolidated.append({
            "score": data["score"],
            "file_path": data["file_path"],
            "components_found": ", ".join(data["components"]),
            "code": "\n\n".join(s[2] for s in kept),
        })

    return sorted(consolidated, key=lambda x: x["score"], reverse=True)


def retrieve(
    query: str, repo_name: str, limit: int = settings.retrieve_limit
) -> list[dict]:
    """End-to-end retrieval: hybrid search + per-file consolidation."""
    raw = retrieve_hybrid(query=query, repo_name=repo_name, limit=limit)
    return consolidate_results(raw)
