import logging

from qdrant_client import QdrantClient
from qdrant_client.http import models

from src.core.config import settings

logger = logging.getLogger(__name__)


class IngestionDiffEngine:
    def __init__(self, collection_name: str = "codebase"):
        self.client = QdrantClient(path=settings.qdrant_path)
        self.collection_name = collection_name

    def get_indexed_file_states(self, repo_name: str) -> dict[str, str]:
        """Returns {file_path: sha256} for all chunks of a repo in Qdrant."""
        file_hashes = {}
        offset = None

        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="repo_name", match=models.MatchValue(value=repo_name)
                        )
                    ]
                ),
                limit=100,
                with_payload=["file_path", "metadata"],
                offset=offset,
            )

            for record in records:
                payload = record.payload or {}
                f_path = payload.get("file_path")
                sha = payload.get("metadata", {}).get("sha256", "")
                if f_path and sha:
                    file_hashes[f_path] = sha

            if offset is None:
                break

        return file_hashes

    def compute_delta(
        self, repo_name: str, incoming_files: list[dict]
    ) -> tuple[list[dict], list[str]]:
        """Compares incoming files against indexed state. Returns (to_process, to_purge)."""
        existing = self.get_indexed_file_states(repo_name)

        to_process = []
        to_purge = []
        incoming_paths = set()

        for file_info in incoming_files:
            path = file_info["file_path"]
            incoming_paths.add(path)

            if path not in existing:
                to_process.append(file_info)
            elif existing[path] != file_info["sha256"]:
                logger.info(f"Modified: {path}")
                to_purge.append(path)
                to_process.append(file_info)

        for path in existing:
            if path not in incoming_paths:
                logger.info(f"Deleted: {path}")
                to_purge.append(path)

        return to_process, to_purge

    def purge_file_vectors(self, repo_name: str, file_paths: list[str]):
        """Deletes all vector points for the given file paths."""
        if not file_paths:
            return

        logger.info(f"Purging {len(file_paths)} stale file(s)")
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.Filter(
                must=[
                    models.FieldCondition(
                        key="repo_name", match=models.MatchValue(value=repo_name)
                    ),
                    models.Filter(
                        should=[
                            models.FieldCondition(
                                key="file_path", match=models.MatchValue(value=p)
                            )
                            for p in file_paths
                        ]
                    ),
                ]
            ),
        )
