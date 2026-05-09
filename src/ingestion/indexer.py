from uuid import uuid4

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.core.config import Config
from src.core.logger import get_logger
from src.ingestion.embedder import encode_query
from src.ingestion.reranker import get_scores

client = QdrantClient(url=Config.qdrant_url, api_key=Config.qdrant_api_key)
COLLECTION_NAME = "codebase"
sparse_model = "Qdrant/bm42-all-minilm-l6-v2-attentions"

logger = get_logger(__name__)


def get_db_client():

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=Config.embed_dim, distance=Distance.COSINE
            ),
        )

    return client


def add_points_to_db(points, batch_size=64):
    get_db_client()
    for i in range(0, len(points), batch_size):
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                PointStruct(id=uuid4(), vector=embed, payload=data)
                for embed, data in points[i : i + batch_size]
            ],
        )


def retrieve(query: str, use_reranker=False):
    get_db_client()
    query_embed = encode_query(query).tolist()
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embed,
        limit=Config.retrieval_k,
        with_payload=True,
        score_threshold=0.35,
    )

    if not use_reranker:
        return results

    rerank_docs = [
        build_rerank_doc(point.payload) if point.payload else ""
        for point in results.points
    ]

    rerank_scores = get_scores(query, rerank_docs)

    if rerank_scores and len(rerank_scores) == len(results.points):
        sorted_results = sorted(
            zip(results.points, rerank_scores), key=lambda x: x[1], reverse=True
        )
        top_results = [
            (
                build_rerank_doc(res[0].payload) if res[0].payload else "NO CODE",
                res[1],
            )
            for res in sorted_results[: Config.final_k]
        ]

        return top_results
    else:
        logger.error(
            f"🚧 Mismatch len: results={len(results.points)} and rerank score={len(rerank_scores or [])}"
        )

    return results


def build_rerank_doc(payload):
    return f"""
FILE: {payload.get("file_path", "")}

LANGUAGE: {payload.get("language", "")}

TYPE: {payload.get("type", "")}

NAME: {payload.get("name", "")}

PARENT: {payload.get("parent", "")}

CODE:
{payload.get("code", "")}
"""
