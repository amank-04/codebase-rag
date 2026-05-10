from src.core.logger import get_logger
from src.ingestion.indexer import retrieve_hybrid

# Ingestion & Database Imports
from src.ingestion.loader import get_username_repo
from src.utils.postprocess import consolidate_results

logger = get_logger(__name__)


def main():
    repo_url = "https://github.com/amank-04/E-Cart.git"

    repo_name = get_username_repo(repo_url)

    query = "How does the admin add a new product to the cart?"
    logger.info(f"🔍 Searching: '{query}'")

    # Fetch slightly more limits because we are going to filter and merge them down
    raw_results = retrieve_hybrid(query=query, repo_name=repo_name, limit=15)

    # Apply Score Threshold and File Merging
    consolidated = consolidate_results(raw_results, score_threshold=0.45)

    print("\n" + "=" * 60)
    print("🏆 TOP SEARCH RESULTS (Consolidated & Filtered)")
    print("=" * 60)

    for i, doc in enumerate(consolidated, 1):
        print(f"\n--- Result {i} (Max Fusion Score: {doc['score']:.4f}) ---")
        print(f"File: {doc['file_path']}")
        print(f"Matched Elements: {doc['components_found']}")
        print("-" * 60)
        print("Code Snippet:")

        # Print the merged code
        code_preview = doc["code"][:500]
        suffix = "...\n" if len(doc["code"]) > 500 else "\n"
        print(code_preview + suffix)


if __name__ == "__main__":
    main()
