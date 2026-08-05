import uuid
import logging

from qdrant_client import QdrantClient, models

from src.core.config import settings
from src.ingestion.embedder import encode_hybrid_query

COLLECTION_NAME = "codebase"
logger = logging.getLogger(__name__)


def _get_client() -> QdrantClient | None:
    """Initializes a Qdrant client in embedded/local mode."""
    try:
        client = QdrantClient(path=settings.qdrant_path)
        for field in ("repo_name", "file_path"):
            client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name=field,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        return client
    except Exception as e:
        logger.error(f"Failed to initialize Qdrant client: {e}")
        return None


client = _get_client()


def _ensure_collection():
    """Creates the hybrid collection if it does not exist."""
    if not client or client.collection_exists(COLLECTION_NAME):
        return

    logger.info(f"Creating collection '{COLLECTION_NAME}'")
    client.create_collection(
        collection_name=COLLECTION_NAME,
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


def add_points_to_db(
    points: list[tuple[list[float], dict, dict]],
    batch_size: int = 64,
) -> None:
    """Upserts hybrid vector points into Qdrant."""
    if not points:
        return
    if not client:
        logger.error("Qdrant client not initialized")
        return

    _ensure_collection()

    try:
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

        logger.info(f"Upserting {len(records)} points")
        client.upload_points(
            collection_name=COLLECTION_NAME, points=records, batch_size=batch_size
        )
    except Exception as e:
        logger.error(f"Failed to upload points: {e}")


def retrieve_hybrid(
    query: str, repo_name: str, limit: int = 5
) -> list[models.ScoredPoint]:
    """Executes hybrid search (dense + sparse RRF fusion) with Angular sibling hydration."""
    if not client:
        logger.error("Qdrant client not initialized")
        return []

    try:
        vectors = encode_hybrid_query(query)

        repo_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="repo_name", match=models.MatchValue(value=repo_name)
                )
            ]
        )

        results = client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=vectors["dense"],
                    using="dense_vector",
                    filter=repo_filter,
                    limit=limit * 2,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=vectors["sparse"]["indices"],
                        values=vectors["sparse"]["values"],
                    ),
                    using="sparse_vector",
                    filter=repo_filter,
                    limit=limit * 2,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        ).points

        return _hydrate_angular_siblings(results, repo_name)

    except Exception as e:
        logger.error(f"Hybrid retrieval failed: {e}")
        return []


def _hydrate_angular_siblings(
    results: list[models.ScoredPoint], repo_name: str
) -> list[models.ScoredPoint]:
    """Fetches companion .ts files for any .component.html results."""
    hydrated = list(results)
    seen_files = set()
    missing_siblings = []

    for res in results:
        file_path = (res.payload or {}).get("file_path", "")
        seen_files.add(file_path)

        if file_path.endswith(".component.html"):
            sibling = file_path.replace(".html", ".ts")
            if sibling not in seen_files:
                missing_siblings.append(sibling)
                seen_files.add(sibling)

    if not missing_siblings or not client:
        return hydrated

    sibling_records, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="repo_name", match=models.MatchValue(value=repo_name)
                ),
                models.FieldCondition(
                    key="file_path", match=models.MatchAny(any=missing_siblings)
                ),
            ]
        ),
        limit=len(missing_siblings),
        with_payload=True,
    )

    last_score = results[-1].score if results else 0.0
    for record in sibling_records:
        hydrated.append(models.ScoredPoint(
            id=record.id,
            version=0,
            score=last_score,
            payload=record.payload,
            vector=None,
        ))

    return hydrated
