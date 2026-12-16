import logging
import sys

from src.config import settings
from src import generate, ingest, prompt, search

logging.basicConfig(level=settings.log_level)

# shortcut: hardcoded REPO_URL and QUERY in src/main.py, upgrade to sys.argv/argparse when dynamic CLI input is needed
REPO_URL = "https://github.com/amank-04/amazon-clone.git"
QUERY = "How does auth work in this project?"


def answer_query(repo_url: str, query: str) -> dict:
    """Retrieves context for an indexed repo and answers via the LLM chain."""
    repo_name = ingest.get_username_repo(repo_url)

    print(f"\nRetrieving context for query: {query!r}", flush=True)
    results = search.retrieve(query=query, repo_name=repo_name)
    print(f"      Found {len(results)} distinct relevant file(s):", flush=True)
    for doc in results:
        print(f"        - {doc['file_path']} (score={doc['score']:.3f})", flush=True)

    if not results:
        msg = "Not found: no relevant code matched the query."
        print(f"\n{msg}\n", flush=True)
        return {
            "repo_name": repo_name,
            "files": [],
            "provider": None,
            "answer": msg,
        }

    print("\nBuilding prompt and querying LLM...", flush=True)
    system_prompt, user_prompt = prompt.build_rag_prompts(query, results)
    print(f"      Prompt built: {len(system_prompt)} chars across {len(results)} file(s).", flush=True)

    provider, answer = generate.generate_rag_response(system_prompt, user_prompt)
    print(f"\n--- Answer ({provider}) ---\n{answer}\n", flush=True)
    return {
        "repo_name": repo_name,
        "files": [doc["file_path"] for doc in results],
        "provider": provider,
        "answer": answer,
    }


def run_pipeline(repo_url: str = REPO_URL, query: str = QUERY) -> str:
    """Runs model check -> ingestion -> retrieval -> prompt -> LLM answer."""
    print("\nChecking embedding models...", flush=True)
    search.ensure_embed_models()

    print(f"\nIngesting repository: {repo_url}", flush=True)
    repo_name, total_chunks = ingest.ingest(repo_url)
    print(f"      Done: repo={repo_name}, new_chunks_built={total_chunks}", flush=True)

    return answer_query(repo_url, query)["answer"]


def main() -> None:
    try:
        run_pipeline()
    except KeyboardInterrupt:
        print("\nInterrupted.", flush=True)
        sys.exit(130)
    except Exception as exc:
        print(f"\n[PIPELINE ERROR] {exc}", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
