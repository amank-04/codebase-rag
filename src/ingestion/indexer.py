import uuid
from typing import Any, Dict, List, Tuple

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from src.core.config import Config
from src.core.logger import get_logger
from src.ingestion.embedder import encode_query
from src.ingestion.reranker import get_scores

TEXT_EMBED_MODEL = "nomic-ai/nomic-embed-text-v1.5"
CODE_EMBED_MODEL = "nomic-ai/nomic-embed-text-v1.5"

COLLECTION_NAME = "codebase"

logger = get_logger(__name__)

client = QdrantClient(url=Config.qdrant_url, api_key=Config.qdrant_api_key)


def init_db() -> None:
    """
    Initializes the Qdrant collection with Named Vectors.
    Call this ONCE at application startup, not on every DB operation.
    """
    if not client.collection_exists(COLLECTION_NAME):
        logger.info(f"🚀 Creating multi-vector collection: {COLLECTION_NAME}")
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "text_vector": VectorParams(
                    size=Config.embed_dim, distance=Distance.COSINE
                ),
                "code_vector": VectorParams(
                    size=Config.embed_dim, distance=Distance.COSINE
                ),
            },
        )
        # Create a payload index on repo_name for lightning-fast multi-tenant filtering
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="repo_name",
            field_schema=PayloadSchemaType.KEYWORD,
        )


def add_points_to_db(
    points: List[Tuple[List[float], List[float], Dict[str, Any]]], batch_size: int = 100
) -> None:
    """
    Upserts chunks using Qdrant's Named Vectors architecture.

    :param points: A list of tuples containing (text_embedding, code_embedding, payload_dict)
    """
    # Use upload_collection for massive performance gains over standard upsert loops
    records = [
        PointStruct(
            id=uuid.uuid4().hex,  # .hex is standard and safer for JSON serialization
            vector={"text_vector": text_embed, "code_vector": code_embed},
            payload=data,
        )
        for text_embed, code_embed, data in points
    ]

    logger.info(f"💾 Upserting {len(records)} points to Qdrant...")
    client.upload_points(
        collection_name=COLLECTION_NAME, points=records, batch_size=batch_size
    )


def retrieve(
    query: str,
    repo_name: str,
    target_vector: str = "text_vector",
    use_reranker: bool = False,
) -> List[Any]:
    """
    Retrieves chunks using a multi-tenant filter.

    :param query: The natural language search query
    :param repo_name: The specific repository to search inside (Multi-tenancy)
    :param target_vector: Which named vector to search against ('text_vector' or 'code_vector')
    """
    query_embed = encode_query(query).tolist()

    # Isolate search to the specific repository using a Payload Filter
    repo_filter = Filter(
        must=[FieldCondition(key="repo_name", match=MatchValue(value=repo_name))]
    )

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query_vector=(target_vector, query_embed),  # Specify which vector to search
        query_filter=repo_filter,  # Apply multi-tenant isolation
        limit=Config.retrieval_k,
        with_payload=True,
        score_threshold=0.35,
    )

    if not use_reranker or not results:
        return results.points

    # --- Reranker Logic ---
    rerank_docs = [
        build_rerank_doc(point.payload) for point in results.points if point.payload
    ]

    rerank_scores = get_scores(query, rerank_docs)

    if rerank_scores and len(rerank_scores) == len(results.points):
        # Bind points to scores, sort, and slice
        sorted_results = sorted(
            zip(results.points, rerank_scores), key=lambda x: x, reverse=True
        )

        top_results = [
            (
                build_rerank_doc(res[0].payload) if res[0].payload else "NO CODE",
                res,
            )
            for res in sorted_results[: Config.final_k]
        ]
        return top_results
    else:
        logger.error(
            f"🚧 Mismatch len: results={len(results.points)} and rerank score={len(rerank_scores or [])}"
        )

    return results.points


def build_rerank_doc(payload: Dict[str, Any]) -> str:
    # Use dict.get with fallbacks cleanly.
    return (
        f"FILE: {payload.get('file_path', '')}\n\n"
        f"LANGUAGE: {payload.get('language', '')}\n\n"
        f"TYPE: {payload.get('type', '')}\n\n"
        f"NAME: {payload.get('name', '')}\n\n"
        f"PARENT: {payload.get('parent', '')}\n\n"
        f"CODE:\n{payload.get('code', '')}\n"
    )
