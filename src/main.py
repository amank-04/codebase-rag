import sys

from src.core.logger import get_logger
from src.generation.llm import generate_rag_response
from src.ingestion.indexer import retrieve_hybrid

# Pipeline Imports
from src.ingestion.loader import get_username_repo
from src.utils.postprocess import consolidate_results

logger = get_logger(__name__)


def main():
    # 1. Setup Target Environment
    repo_url = "https://github.com/amank-04/E-Cart.git"
    repo_name = get_username_repo(repo_url)

    print("\n" + "=" * 60)
    print(f"🚀 Codebase RAG Engine Initialized: {repo_name}")
    print("🧠 Engine: Qdrant Native Hybrid + Qwen2.5-Coder (Ollama)")
    print("💡 Type 'exit' or 'quit' to shut down the server.")
    print("=" * 60 + "\n")

    #  The Interactive RAG Loop
    while True:
        try:
            # Get user input
            query = input("🧑‍💻 You: ")

            # Check for exit commands
            if query.strip().lower() in ["exit", "quit", "q"]:
                print("\n👋 Shutting down RAG Engine. Goodbye!")
                sys.exit(0)

            if not query.strip():
                continue

            logger.info(f"🔍 Searching Qdrant for: '{query}'")

            # --- STEP A: NATIVE HYBRID RETRIEVAL ---
            # Fetch raw chunks using Nomic Dense + BM42 Sparse + RRF Fusion
            raw_results = retrieve_hybrid(query=query, repo_name=repo_name, limit=15)

            # --- STEP B: POST-PROCESSING ---
            # Drop low scores, merge siblings, and sort by line number!
            consolidated = consolidate_results(raw_results, score_threshold=0.45)

            if not consolidated:
                print(
                    "\n🤖 LLM: I couldn't find any relevant code for that query in the database.\n"
                )
                continue

            # --- STEP C: LLM GENERATION ---
            # Stream the answer directly to the terminal
            generate_rag_response(query=query, retrieved_payloads=consolidated)

            # Add a clean line break before the next prompt
            print("\n" + "-" * 60)

        except KeyboardInterrupt:
            # Handle Ctrl+C gracefully
            print("\n\n👋 Process interrupted. Shutting down gracefully...")
            sys.exit(0)
        except Exception as e:
            logger.error(f"Pipeline crashed during execution: {e}")


if __name__ == "__main__":
    main()
