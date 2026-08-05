import asyncio
import concurrent
import concurrent.futures
import logging
import multiprocessing
import sys
import time
from itertools import islice

from src.core.logger import setup_logging
from src.generation.llm import stream_rag_response
from src.ingestion.diff_engine import IngestionDiffEngine
from src.ingestion.embedder import encode_dual_vectors
from src.ingestion.indexer import add_points_to_db, retrieve_hybrid
from src.ingestion.loader import get_username_repo, repo_loader
from src.parsers.parser import GlobalParser
from src.utils.postprocess import consolidate_results

setup_logging()
logger = logging.getLogger(__name__)


# ===========================
# CONFIGURE THESE CONSTANTS
# ===========================
REPO_URL = "https://github.com/fastapi/fastapi.git"
QUERY = "How does FastAPI handle dependency injection?"


def chunked_iterable(iterable, size):
    """Yield successive n-sized chunks from an iterable."""
    it = iter(iterable)
    while True:
        chunk = list(islice(it, size))
        if not chunk:
            break
        yield chunk


def _parse_single_file(file_dict: dict) -> list[dict]:
    """Top-level function for the multiprocessing pool to execute."""
    # The GlobalParser must be instantiated inside the worker process
    # because C-extensions (Tree-sitter) often cannot be pickled safely.
    parser = GlobalParser()
    content = file_dict.get("content") or ""
    file_path = file_dict.get("file_path") or ""

    parsed_chunks = parser.parse_file(file_path, content)
    return [chunk.to_dict() for chunk in parsed_chunks]


def add_new_repo(repo_url: str):
    """Handles ETL: Extracts code, parses, embeds, and indexes to Qdrant."""
    start_time = time.perf_counter()

    logger.info(f"Ingestion started for: {repo_url}")

    try:
        repo_name = get_username_repo(repo_url)
        all_incoming_files = repo_loader(repo_url)

        if not all_incoming_files:
            logger.warning("No files found to ingest")
            return

        diff_engine = IngestionDiffEngine()

        # Calculate changes
        files_to_process, paths_to_purge = diff_engine.compute_delta(
            repo_name, all_incoming_files
        )

        logger.info(
            f"Diff completed: {len(all_incoming_files)} total, "
            f"{len(files_to_process)} to process, {len(paths_to_purge)} to purge"
        )

        # Remove modified/deleted files
        if paths_to_purge:
            diff_engine.purge_file_vectors(repo_name, paths_to_purge)

        # Exit if no changes found
        if not files_to_process:
            logger.info("Pipeline bypassed: no changes detected")
            return

        # Concurrent AST Parsing
        all_chunk_dicts = []
        cpu_cores = max(1, multiprocessing.cpu_count() - 1)

        with concurrent.futures.ProcessPoolExecutor(max_workers=cpu_cores) as executor:
            results = executor.map(_parse_single_file, files_to_process)
            for file_chunks in results:
                if file_chunks:
                    all_chunk_dicts.extend(file_chunks)

        # Embedding & Hydrating Hashes
        points = []
        BATCH_SIZE = 256

        # Map SHA-256 values with chunk file's state hash
        sha_lookup = {f["file_path"]: f["sha256"] for f in files_to_process}

        for chunk_batch in chunked_iterable(all_chunk_dicts, BATCH_SIZE):
            embeddings = encode_dual_vectors(chunk_batch)

            for chunk, embed in zip(chunk_batch, embeddings):
                # Inject hash into metadata
                chunk_metadata = chunk["metadata"]
                chunk_metadata["sha256"] = sha_lookup.get(chunk["file_path"], "")

                points.append(
                    (
                        embed["dense_vector"],
                        embed["sparse_vector"],
                        {
                            "id": chunk["chunk_id"],
                            "type": chunk["code_type"],
                            "name": chunk["name"],
                            "parent": chunk["parent"],
                            "file_path": chunk["file_path"],
                            "lang": chunk["language"],
                            "code": chunk["code"],
                            "metadata": chunk_metadata,
                            "repo_name": repo_name,
                        },
                    )
                )

        # Concurrent Database Upload
        UPLOAD_BATCH_SIZE = 100
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futures = [
                executor.submit(add_points_to_db, b)
                for b in chunked_iterable(points, UPLOAD_BATCH_SIZE)
            ]
            concurrent.futures.wait(futures)

        duration = time.perf_counter() - start_time
        logger.info(
            f"Ingestion completed: {len(points)} vectors in {round(duration, 2)}s"
        )
    except Exception as e:
        logger.error(f"Ingestion crashed: {e}", exc_info=True)
        raise


def chat_codebase(repo_url: str, query: str):
    """Handles Inference: retrieval and LLM generation with terminal output."""
    repo_name = get_username_repo(repo_url)

    print("\n" + "=" * 60)
    print(f"Codebase RAG Engine: {repo_name}")
    print("=" * 60 + "\n")

    try:
        if not query.strip():
            return

        logger.info(f"Searching Qdrant for: '{query}'")

        # Native Hybrid Retrieval
        raw_results = retrieve_hybrid(query=query, repo_name=repo_name, limit=25)

        # Post Processing
        consolidated = consolidate_results(raw_results, score_threshold=0.30)

        print("--- FILES SENT TO LLM ---")
        for doc in consolidated:
            print(f"  - {doc['file_path']}")
        print("-------------------------\n")

        if not consolidated:
            print("No relevant code found for that query.\n")
            return

        # LLM Generation (async consumed synchronously)
        async def _stream():
            async for chunk in stream_rag_response(
                query=query, retrieved_payloads=consolidated
            ):
                content = chunk.get("message", {}).get("content", "")
                if content:
                    print(content, end="", flush=True)

        asyncio.run(_stream())
        print("\n")

    except KeyboardInterrupt:
        print("\n\nProcess interrupted. Shutting down.")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Pipeline crashed: {e}")


if __name__ == "__main__":
    # ===========================
    # STEP-BY-STEP PIPELINE
    # ===========================

    # Step 1: Ingest the repository
    print(f"\n[Step 1] Ingesting: {REPO_URL}")
    add_new_repo(REPO_URL)

    # Step 2: Query the codebase
    print(f"\n[Step 2] Querying: {QUERY}")
    chat_codebase(REPO_URL, QUERY)
