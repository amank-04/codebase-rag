from qdrant_client import QdrantClient
from qdrant_client.http import models

from src.core.config import settings
from src.core.logger import get_logger

logger = get_logger(__name__)


class IngestionDiffEngine:
    def __init__(self, collection_name: str = "codebase_rag"):
        self.client = QdrantClient(
            url=settings.qdrant_url, api_key=settings.qdrant_api_key
        )
        self.collection_name = collection_name

    def get_indexed_file_states(self, repo_name: str) -> dict[str, str]:
        """
        Scrolls through Qdrant to reconstruct a map of {file_path: sha256_hash}
        currently sitting in the vector database for a specific repository.
        """
        file_hashes = {}
        offset = None

        # Paginate through Qdrant payloads matching repo_name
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
                payload = record.payload
                if payload and "file_path" in payload:
                    f_path = payload["file_path"]

                    # Extract hash from chunk
                    sha = payload.get("metadata", {}).get("sha256", "")
                    if sha:
                        file_hashes[f_path] = sha

            if offset is None:
                break

        return file_hashes

    def compute_delta(
        self, repo_name: str, incoming_files: list[dict]
    ) -> tuple[list[dict], list[str]]:
        """
        Compares incoming file structures against existing Qdrant records.
        Returns:
          - files_to_process: Files that are completely new or modified.
          - paths_to_purge: File paths whose old vectors must be wiped out of Qdrant.
        """
        existing_states = self.get_indexed_file_states(repo_name)

        files_to_process = []
        paths_to_purge = []
        incoming_paths = set()

        # New or Modified files
        for file_info in incoming_files:
            path = file_info["file_path"]
            incoming_paths.add(path)
            current_hash = file_info["sha256"]

            if path not in existing_states:
                # New file
                files_to_process.append(file_info)
            elif existing_states[path] != current_hash:
                # Modified file replace with changes
                logger.info("file_modification_detected", file_path=path)
                paths_to_purge.append(path)
                files_to_process.append(file_info)

        # Deleted files
        for path in existing_states.keys():
            if path not in incoming_paths:
                logger.info("file_deletion_detected", file_path=path)
                paths_to_purge.append(path)

        return files_to_process, paths_to_purge

    def purge_file_vectors(self, repo_name: str, file_paths: list[str]):
        """Surgically deletes vector nodes associated with given file paths."""
        if not file_paths:
            return

        logger.info("purging_stale_vectors", count=len(file_paths))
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
