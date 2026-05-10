import pickle

from src.core.logger import get_logger
from src.ingestion.embedder import encode_dual_vectors
from src.ingestion.indexer import add_points_to_db, init_db, retrieve_hybrid

# Ingestion & Database Imports
from src.ingestion.loader import get_username_repo, repo_loader

# The new Strategy-Pattern Parser
from src.parsers.parser import GlobalParser

logger = get_logger(__name__)


def main():
    repo_url = "https://github.com/amank-04/E-Cart.git"

    repo_name = get_username_repo(repo_url)

    query = "How does the admin add a new product to the cart?"
    logger.info(f"🔍 Searching: '{query}'")

    # This calls Qdrant's native prefetch API for Reciprocal Rank Fusion
    results = retrieve_hybrid(query=query, repo_name=repo_name, limit=3)

    print("\n" + "=" * 60)
    print("🏆 TOP SEARCH RESULTS (Reciprocal Rank Fusion)")
    print("=" * 60)

    for i, res in enumerate(results, 1):
        payload = res.payload or {}
        metadata = payload.get("metadata", {})

        print(f"\n--- Result {i} (Fusion Score: {res.score:.4f}) ---")
        print(f"File:  {payload.get('file_path')}")
        print(f"Type:  {payload.get('code_type')} | Name: {payload.get('name')}")

        # Display rich metadata if the TS AST Parser extracted it
        if metadata.get("docstring"):
            print(f"Docs:  {metadata.get('docstring')}")
        if metadata.get("signature"):
            print(f"Sign:  {metadata.get('signature')}")

        print("-" * 60)
        print("Code Snippet:")
        # Print just the first 300 chars to avoid terminal flooding
        code_preview = payload.get("code", "")[:300]
        suffix = "...\n" if len(payload.get("code", "")) > 300 else "\n"
        print(code_preview + suffix)


if __name__ == "__main__":
    main()
