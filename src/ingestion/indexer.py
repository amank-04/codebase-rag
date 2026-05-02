from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from src.core.config import Config


def get_db_client():
    client = QdrantClient(url=Config.qdrant_url)

    COLLECTION_NAME = "codebase"

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vector_config=VectorParams(size=384, distance=Distance.COSINE),
        )

    return client
