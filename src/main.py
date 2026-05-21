import sys
import time

from src.core.logger import get_logger
from src.core.metrics import ACTIVE_INGESTION_TASKS, INGESTION_DURATION, PIPELINE_ERRORS
from src.generation.llm import stream_rag_response
from src.ingestion.embedder import encode_dual_vectors
from src.ingestion.indexer import add_points_to_db, retrieve_hybrid
from src.ingestion.loader import get_username_repo, repo_loader
from src.parsers.parser import GlobalParser
from src.utils.postprocess import consolidate_results

logger = get_logger(__name__)


def add_new_repo(repo_url: str):
    """Handles ETL: Extracts code, parses, embeds, and indexes to Qdrant."""
    start_time = time.perf_counter()
    ACTIVE_INGESTION_TASKS.inc()

    log = logger.bind(repo=repo_url)
    log.info("ingestion_started")

    try:
        repo_name = get_username_repo(repo_url)
        files = repo_loader(repo_url)

        parser = GlobalParser()
        logger.info(f"⚙️ Parsing {len(files)} files for {repo_name}")

        points = []
        for f in files:
            content = f.get("content") or ""
            file_path = f.get("file_path") or ""

            parsed = parser.parse_file(file_path, content)

            if not parsed:
                continue

            chunk_dicts = [chunk.to_dict() for chunk in parsed]

            embeddings = encode_dual_vectors(chunk_dicts)

            for chunk, embed in zip(parsed, embeddings):
                points.append(
                    (
                        embed["dense_vector"],
                        embed["sparse_vector"],
                        {
                            "id": chunk.chunk_id,
                            "type": chunk.code_type,
                            "name": chunk.name,
                            "parent": chunk.parent,
                            "file_path": chunk.file_path,
                            "lang": chunk.language,
                            "code": chunk.code,
                            "metadata": chunk.metadata,
                            "repo_name": repo_name,
                        },
                    )
                )

            add_points_to_db(points)
        duration = time.perf_counter() - start_time
        INGESTION_DURATION.labels(repo_name=repo_url, status="success").observe(
            duration
        )
        log.info("ingestion_completed", duration=duration, total_chunks=len(points))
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
