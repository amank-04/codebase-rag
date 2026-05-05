from uuid import uuid4

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from core.config import Config
from ingestion.embedder import encode_query

client = QdrantClient(url=Config.qdrant_url, api_key=Config.qdrant_api_key)
COLLECTION_NAME = "codebase"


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


def retrieve(query: str):
    get_db_client()
    query_embed = encode_query(query).tolist()
    print(f"\n\n {query_embed} \n\n")
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embed,
        limit=Config.top_k,
        with_payload=True,
    )

    return results
