import uuid
from typing import Any, Dict, List, Tuple

from qdrant_client import QdrantClient, models

from src.core.config import Config
from src.core.logger import get_logger
from src.ingestion.embedder import encode_hybrid_query

COLLECTION_NAME = "codebase"

logger = get_logger(__name__)

# Reusing the client connection is critical for performance
client = QdrantClient(url=Config.qdrant_url, api_key=Config.qdrant_api_key)


def init_db() -> None:
    """
    Initializes the Qdrant collection with both Dense (Text) and Sparse (BM42) Vectors.
    Call this ONCE at application startup.
    """
    if not client.collection_exists(COLLECTION_NAME):
        logger.info(f"🚀 Creating hybrid multi-vector collection: {COLLECTION_NAME}")
        client.create_collection(
            collection_name=COLLECTION_NAME,
            # Dense Vector Configuration (Nomic)
            vectors_config={
                "text_vector": models.VectorParams(
                    size=Config.embed_dim, distance=models.Distance.COSINE
                ),
            },
            # Sparse Vector Configuration (BM42)
            sparse_vectors_config={"sparse_vector": models.SparseVectorParams()},
        )
        # Create a payload index on repo_name for lightning-fast multi-tenant filtering
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="repo_name",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )


def add_points_to_db(
    points: List[Tuple[List[float], Dict[str, List[float]], Dict[str, Any]]],
    batch_size: int = 64,
) -> None:
    """
    Upserts chunks using Qdrant's Hybrid Vectors architecture.

    :param points: A list of tuples containing (dense_embedding, sparse_embedding_dict, payload_dict)
    """
    records = [
        models.PointStruct(
            id=uuid.uuid4().hex,  # .hex is standard and safer for JSON serialization
            vector={
                "text_vector": dense_embed,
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


def retrieve_hybrid(query: str, repo_name: str, limit: int = 5):
    """
    Executes a blazing fast Native Hybrid Search in Qdrant.
    Fuses exact keyword matches (Sparse) with semantic intent (Dense).
    """
    # 1. Encode the user query into Dense (Nomic) and Sparse (BM42) formats
    query_vectors = encode_hybrid_query(query)

    # 2. Multi-tenant isolation filter
    repo_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="repo_name", match=models.MatchValue(value=repo_name)
            )
        ]
    )

    # 3. Use Prefetch to tell Qdrant to search BOTH vectors and fuse the scores
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            # Dense Semantic Search
            models.Prefetch(
                query=query_vectors["dense"],
                using="text_vector",
                filter=repo_filter,
                limit=limit * 2,  # Fetch extra to give the fusion algorithm options
            ),
            # Sparse Keyword Search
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
        query=models.FusionQuery(fusion=models.Fusion.RRF),  # The magic fusion engine!
        limit=limit,
        with_payload=True,
    )

    return results.points
