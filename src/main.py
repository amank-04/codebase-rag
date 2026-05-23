import concurrent
import concurrent.futures
import multiprocessing
import sys
import time
from itertools import islice

from src.core.logger import get_logger
from src.core.metrics import ACTIVE_INGESTION_TASKS, INGESTION_DURATION, PIPELINE_ERRORS
from src.generation.llm import stream_rag_response
from src.ingestion.diff_engine import IngestionDiffEngine
from src.ingestion.embedder import encode_dual_vectors
from src.ingestion.indexer import add_points_to_db, retrieve_hybrid
from src.ingestion.loader import get_username_repo, repo_loader
from src.parsers.parser import GlobalParser
from src.utils.postprocess import consolidate_results

logger = get_logger(__name__)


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
    ACTIVE_INGESTION_TASKS.inc()

    log = logger.bind(repo=repo_url)
    log.info("ingestion_started")

    try:
        repo_name = get_username_repo(repo_url)
        all_incoming_files = repo_loader(repo_url)

        if not all_incoming_files:
            log.warn("no files found to ingest")

        diff_engine = IngestionDiffEngine()

        # Calculate changes
        files_to_process, paths_to_purge = diff_engine.compute_delta(
            repo_name, all_incoming_files
        )

        log.info(
            "diff_calculation_completed",
            total_incoming=len(all_incoming_files),
            to_process=len(files_to_process),
            to_purge=len(paths_to_purge),
        )

        # Remove modified/deleted files
        if paths_to_purge:
            diff_engine.purge_file_vectors(repo_name, paths_to_purge)

        # Exit if no changes found
        if not files_to_process:
            log.info("pipeline_bypassed_no_changes_detected")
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
        log.info(
            "ingestion_pipeline_completed",
            duration_s=round(duration, 4),
            vectors_inserted=len(points),
        )
    except Exception as e:
        duration = time.perf_counter() - start_time
        PIPELINE_ERRORS.labels(module="ingestion", error_type=type(e).__name__).inc()
        INGESTION_DURATION.labels(repo_name=repo_url, status="failed").observe(duration)
        log.error("ingestion_crashed", error=str(e), exc_info=True)
        raise
    finally:
        ACTIVE_INGESTION_TASKS.dec()


def chat_codebase(repo_url: str, query: str):
    """Handles Inference: Manages the terminal UI, retrieval, and LLM generation."""
    repo_name = get_username_repo(repo_url)

    print("\n" + "=" * 60)
    print(f"🚀 Codebase RAG Engine Initialized: {repo_name}")
    print("🧠 Engine: Qdrant Native Hybrid + Qwen2.5-Coder (Ollama)")
    print("=" * 60 + "\n")

    # The Interactive RAG Loop
    try:
        if query.strip().lower() in ["exit", "quit", "q"]:
            print("\n👋 Shutting down RAG Engine. Goodbye!")
            sys.exit(0)

        if not query.strip():
            return

        logger.info(f"🔍 Searching Qdrant for: '{query}'")

        #  Native Hybrid Retrival
        raw_results = retrieve_hybrid(query=query, repo_name=repo_name, limit=25)

        # Post Processing
        consolidated = consolidate_results(raw_results, score_threshold=0.30)

        print("\n--- DEBUG: FILES SENT TO LLM ---")
        for doc in consolidated:
            print(f"- {doc['file_path']}")
        print("--------------------------------\n")

        if not consolidated:
            print(
                "\n🤖 LLM: I couldn't find any relevant code for that query in the database.\n"
            )

        # LLM Generation
        stream_rag_response(query=query, retrieved_payloads=consolidated)

    except KeyboardInterrupt:
        print("\n\n👋 Process interrupted. Shutting down gracefully...")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Pipeline crashed during execution: {e}")


if __name__ == "__main__":
    parser = GlobalParser()
    with open("src/test_py.py", "r") as f:
        data = f.read()

    parsed = parser.parse_file("src/test_py.py", data)
    with open("parsed_test_py", "w") as f:
        f.write(str(parsed))
