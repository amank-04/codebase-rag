import sys

from src.core.logger import get_logger
from src.generation.llm import generate_rag_response
from src.ingestion.embedder import encode_dual_vectors
from src.ingestion.indexer import add_points_to_db, retrieve_hybrid

# Pipeline Imports
from src.ingestion.loader import get_username_repo, repo_loader
from src.parsers.parser import GlobalParser
from src.utils.postprocess import consolidate_results

logger = get_logger(__name__)


def add_new_repo(repo_url: str):
    """Handles ETL: Extracts code, parses, embeds, and indexes to Qdrant."""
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

    logger.info(f"🧩 Total Points: {len(points)}")
    logger.info("💾 Saving to DB...")
    add_points_to_db(points)
    logger.info("✅ Data successfully saved to DB")


def chat_codebase(repo_url: str, query: str):
    """Handles Inference: Manages the terminal UI, retrieval, and LLM generation."""
    repo_name = get_username_repo(repo_url)

    print("\n" + "=" * 60)
    print(f"🚀 Codebase RAG Engine Initialized: {repo_name}")
    print("🧠 Engine: Qdrant Native Hybrid + Qwen2.5-Coder (Ollama)")
    print("💡 Type 'exit' or 'quit' to shut down the server.")
    print("=" * 60 + "\n")

    # The Interactive RAG Loop
    # while True:
    try:
        # query = input("🧑‍💻 You: ")

        if query.strip().lower() in ["exit", "quit", "q"]:
            print("\n👋 Shutting down RAG Engine. Goodbye!")
            sys.exit(0)

        if not query.strip():
            return
            # continue

        logger.info(f"🔍 Searching Qdrant for: '{query}'")

        # --- STEP A: NATIVE HYBRID RETRIEVAL ---
        raw_results = retrieve_hybrid(query=query, repo_name=repo_name, limit=25)

        # --- STEP B: POST-PROCESSING ---
        consolidated = consolidate_results(raw_results, score_threshold=0.30)

        print("\n--- DEBUG: FILES SENT TO LLM ---")
        for doc in consolidated:
            print(f"- {doc['file_path']}")
        print("--------------------------------\n")

        if not consolidated:
            print(
                "\n🤖 LLM: I couldn't find any relevant code for that query in the database.\n"
            )
            # continue

        # --- STEP C: LLM GENERATION ---
        generate_rag_response(query=query, retrieved_payloads=consolidated)
        print("\n" + "-" * 60)

    except KeyboardInterrupt:
        print("\n\n👋 Process interrupted. Shutting down gracefully...")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Pipeline crashed during execution: {e}")


if __name__ == "__main__":
    target_repo = "https://github.com/gothinkster/react-redux-realworld-example-app.git"

    # 1. First, index the repo (You can comment this out after the first run!)
    # add_new_repo(target_repo)

    # 2. Then, launch the chat interface
    query = (
        "How does the app integrate with Stripe to process premium user subscriptions?"
    )
    chat_codebase(target_repo, query)
