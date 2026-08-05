import asyncio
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

REPO_URL = "https://github.com/fastapi/fastapi.git"
QUERY = "How does FastAPI handle dependency injection?"

PARSE_BATCH_SIZE = 256
UPLOAD_BATCH_SIZE = 100


def chunked_iterable(iterable, size):
    """Yields successive n-sized chunks from an iterable."""
    it = iter(iterable)
    while True:
        chunk = list(islice(it, size))
        if not chunk:
            break
        yield chunk


def _parse_single_file(file_dict: dict) -> list[dict]:
    """Parses a single file using Tree-sitter AST (process-safe)."""
    parser = GlobalParser()
    content = file_dict.get("content") or ""
    file_path = file_dict.get("file_path") or ""
    return [chunk.to_dict() for chunk in parser.parse_file(file_path, content)]


def add_new_repo(repo_url: str):
    """Full ETL pipeline: clone/read, parse, embed, index."""
    start = time.perf_counter()
    logger.info(f"Ingestion started: {repo_url}")

    repo_name = get_username_repo(repo_url)
    files = repo_loader(repo_url)

    if not files:
        logger.warning("No files found")
        return

    diff = IngestionDiffEngine()
    to_process, to_purge = diff.compute_delta(repo_name, files)

    logger.info(f"Diff: {len(files)} total, {len(to_process)} changed, {len(to_purge)} stale")

    if to_purge:
        diff.purge_file_vectors(repo_name, to_purge)

    if not to_process:
        logger.info("No changes detected, skipping")
        return

    # AST parsing (multiprocess)
    all_chunks = []
    workers = max(1, multiprocessing.cpu_count() - 1)

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for file_chunks in pool.map(_parse_single_file, to_process):
            if file_chunks:
                all_chunks.extend(file_chunks)

    # Embed and build upload points
    sha_lookup = {f["file_path"]: f["sha256"] for f in to_process}
    points = []

    for batch in chunked_iterable(all_chunks, PARSE_BATCH_SIZE):
        embeddings = encode_dual_vectors(batch)

        for chunk, embed in zip(batch, embeddings):
            chunk["metadata"]["sha256"] = sha_lookup.get(chunk["file_path"], "")
            points.append((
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
                    "metadata": chunk["metadata"],
                    "repo_name": repo_name,
                },
            ))

    # Upload (threaded)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(add_points_to_db, b) for b in chunked_iterable(points, UPLOAD_BATCH_SIZE)]
        concurrent.futures.wait(futures)

    logger.info(f"Ingestion done: {len(points)} vectors in {time.perf_counter() - start:.2f}s")


def chat_codebase(repo_url: str, query: str):
    """Retrieves context and streams an LLM response to stdout."""
    if not query.strip():
        return

    repo_name = get_username_repo(repo_url)
    logger.info(f"Querying: '{query}'")

    raw_results = retrieve_hybrid(query=query, repo_name=repo_name, limit=25)
    consolidated = consolidate_results(raw_results, score_threshold=0.30)

    print(f"\n--- {len(consolidated)} files retrieved ---")
    for doc in consolidated:
        print(f"  {doc['file_path']}")
    print()

    if not consolidated:
        print("No relevant code found.\n")
        return

    async def _stream():
        async for chunk in stream_rag_response(query=query, retrieved_payloads=consolidated):
            content = chunk.get("message", {}).get("content", "")
            if content:
                print(content, end="", flush=True)

    asyncio.run(_stream())
    print("\n")


if __name__ == "__main__":
    try:
        print(f"\n[1/2] Ingesting: {REPO_URL}")
        add_new_repo(REPO_URL)

        print(f"\n[2/2] Querying: {QUERY}")
        chat_codebase(REPO_URL, QUERY)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(0)
