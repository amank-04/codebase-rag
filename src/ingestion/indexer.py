import uuid
from typing import Any, Dict, List, Tuple

from qdrant_client import QdrantClient, models

from src.core.config import settings
from src.core.logger import get_logger
from src.ingestion.embedder import encode_hybrid_query

COLLECTION_NAME = "codebase"

logger = get_logger(__name__)


def setup_qdrant_indices(client, collection_name: str):
    """Creates B-Tree indices on metadata fields for instantaneous filtering."""
    # Index the repository name for fast tenant isolation
    client.create_payload_index(
        collection_name=collection_name,
        field_name="repo_name",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )

    # Index the file path for fast diff engine purges
    client.create_payload_index(
        collection_name=collection_name,
        field_name="file_path",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )


# Reusing the client connection is critical for performance
try:
    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        check_compatibility=False,
    )
    setup_qdrant_indices(client, COLLECTION_NAME)
except Exception as e:
    logger.error(f"🚨 Failed to connect to Qdrant client: {e}")
    client = None


def setup_collection(client: QdrantClient, collection_name: str = COLLECTION_NAME):
    """
    Checks if the collection exists. If not, creates it safely.
    """
    try:
        if not client.collection_exists(collection_name):
            logger.info(
                f"🛠️ Collection '{collection_name}' not found. Creating new Hybrid collection..."
            )

            # Using Matryoshka truncation in Config, default to 768 for Nomic
            dense_dim = settings.embed_dim if hasattr(settings, "embed_dim") else 768

            client.create_collection(
                collection_name=collection_name,
                vectors_config={
                    # Dense Vector
                    "dense_vector": models.VectorParams(
                        size=dense_dim,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    # BM42 Sparse Vector
                    "sparse_vector": models.SparseVectorParams()
                },
            )
            logger.info("✅ Hybrid Collection created successfully.")
    except Exception as e:
        logger.error(f"❌ Failed to setup Qdrant collection: {e}")
        raise  # Stop execution when database schema creation failed


def add_points_to_db(
    points: List[Tuple[List[float], Dict[str, List[float]], Dict[str, Any]]],
    batch_size: int = 64,
) -> None:
    """
    Upserts chunks using Qdrant's Hybrid Vectors architecture with safe error handling.
    """
    if not points:
        logger.warning("⚠️ No points provided to insert into Qdrant. Skipping.")
        return

    if not client:
        logger.error("🚨 Qdrant client is not initialized. Cannot upload points.")
        return

    # Ensure DB exists before uploading
    setup_collection(client=client, collection_name=COLLECTION_NAME)

    try:
        records = [
            models.PointStruct(
                # Fallback to uuid4 only if it's somehow missing.
                id=data.get("id", uuid.uuid4().hex),
                vector={
                    "dense_vector": dense_embed,
                    "sparse_vector": models.SparseVector(
                        indices=[int(idx) for idx in sparse_embed["indices"]],
                        values=sparse_embed["values"],
                    ),
                },
                payload=data,
            )
            for dense_embed, sparse_embed, data in points
        ]

        logger.info(f"💾 Upserting {len(records)} points to Qdrant...")
        client.upload_points(
            collection_name=COLLECTION_NAME, points=records, batch_size=batch_size
        )
        logger.info("✅ Successfully upserted points to Qdrant.")

    except Exception as e:
        logger.error(f"❌ Error while uploading points to Qdrant: {e}")


def retrieve_hybrid(
    query: str, repo_name: str, limit: int = 5
) -> list[models.ScoredPoint]:
    """
    Executes Native Hybrid Search with robust exception handling.
    """
    if not client:
        logger.error("🚨 Qdrant client not initialized. Returning empty results.")
        return []

    try:
        query_vectors = encode_hybrid_query(query)

        repo_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="repo_name", match=models.MatchValue(value=repo_name)
                )
            ]
        )

        # base hybrid search
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                models.Prefetch(
                    query=query_vectors["dense"],
                    using="dense_vector",
                    filter=repo_filter,
                    limit=limit * 2,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=query_vectors["sparse"]["indices"],
                        values=query_vectors["sparse"]["values"],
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

        # component hydration strategy
        hydrated_results: list[models.ScoredPoint] = []
        seen_files = set()

        missing_siblings = []
        for res in results:
            payload = res.payload or {}
            file_path = payload.get("file_path", "")

            hydrated_results.append(res)
            seen_files.add(file_path)

            # hydration for Angular templates
            if file_path.endswith(".component.html"):
                sibling_ts_path = file_path.replace(".html", ".ts")

                if sibling_ts_path not in seen_files:
                    logger.info(f"💧 Hydrating missing sibling: {sibling_ts_path}")

                    missing_siblings.append(sibling_ts_path)
                    seen_files.add(sibling_ts_path)

        if missing_siblings:
            sibling_records, _ = client.scroll(
                collection_name=COLLECTION_NAME,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="repo_name", match=models.MatchValue(value=repo_name)
                        ),
                        models.FieldCondition(
                            key="file_path", match=models.MatchAny(any=missing_siblings)
                        ),  # Single batch query!
                    ]
                ),
                limit=len(missing_siblings),
                with_payload=True,
            )

            # type-casting
            for record in sibling_records:
                hydrated_point = models.ScoredPoint(
                    id=record.id,
                    version=0,
                    score=res.score,
                    payload=record.payload,
                    vector=None,
                )
                hydrated_results.append(hydrated_point)

        return hydrated_results

    except Exception as e:
        logger.error(f"❌ Error during Qdrant hybrid retrieval: {e}")
        return []
