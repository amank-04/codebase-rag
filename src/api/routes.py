import json
import os

from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import StreamingResponse

from src.api.models import ChatRequest, RepoIngestRequest, RepoStatusResponse
from src.core.logger import get_logger
from src.generation.llm import stream_rag_response
from src.ingestion.indexer import retrieve_hybrid
from src.ingestion.loader import get_username_repo
from src.ingestion.rerank import CrossEncoderReranker
from src.main import add_new_repo
from src.utils.postprocess import consolidate_results

router = APIRouter()
REPO_DB_FILE = "data/indexed_repos.json"
logger = get_logger(__name__)
reranker = CrossEncoderReranker()


def get_indexed_repos() -> list[dict]:
    if os.path.exists(REPO_DB_FILE):
        with open(REPO_DB_FILE, "r") as f:
            return json.load(f)
    return []


def _background_ingest_task(target: str, repo_name: str):
    """Executes the ETL pipeline in the background and saves state upon success."""
    try:
        add_new_repo(target)
        repos = get_indexed_repos()
        if not any(r["name"] == repo_name for r in repos):
            repos.append({"name": repo_name, "target": target})
            os.makedirs(os.path.dirname(REPO_DB_FILE), exist_ok=True)
            with open(REPO_DB_FILE, "w") as f:
                json.dump(repos, f)
    except Exception as e:
        logger.error(f"Background ingest failed for {repo_name}: {e}")


@router.post("/v1/repos", response_model=RepoStatusResponse, status_code=202)
async def ingest_repository(
    request: RepoIngestRequest, background_tasks: BackgroundTasks
):
    """Triggers a background job to clone, parse, and index a codebase."""
    repo_name = get_username_repo(request.target)

    # Check if already indexed
    existing = get_indexed_repos()
    if any(r["name"] == repo_name for r in existing):
        return RepoStatusResponse(
            name=repo_name, target=request.target, status="already_indexed"
        )

    # Dispatch to background worker
    background_tasks.add_task(_background_ingest_task, request.target, repo_name)

    return RepoStatusResponse(
        name=repo_name, target=request.target, status="indexing_started"
    )


@router.get("/v1/repos")
async def list_repositories():
    """Returns all successfully indexed codebases."""
    return {"repositories": get_indexed_repos()}


@router.post("/v1/chat")
async def chat_with_codebase(request: ChatRequest):
    """Streams the RAG LLM response via Server-Sent Events (SSE)."""

    # Verify repo exists
    existing = get_indexed_repos()
    if not any(r["name"] == request.repo_name for r in existing):
        raise HTTPException(status_code=404, detail="Repository not found in index.")

    # Retrieve Context
    raw_results = retrieve_hybrid(
        query=request.query, repo_name=request.repo_name, limit=40
    )
    consolidated = consolidate_results(raw_results, score_threshold=0.10)

    final_context = reranker.rerank(
        query=request.query,
        retrieved_docs=consolidated,
        top_k=5,
        confidence_threshold=0.30,
    )

    if not final_context:

        async def empty_stream():
            yield "data: I cannot find the answer in the provided codebase context.\n\n"

        return StreamingResponse(empty_stream(), media_type="text/event-stream")

    # Stream LLM Output
    async def llm_stream_generator():
        stream = stream_rag_response(
            query=request.query, retrieved_payloads=consolidated
        )
        for chunk in stream:
            content = chunk.get("message", {}).get("content", "")
            if content:
                # SSE format requires 'data: <payload>\n\n'
                yield f"data: {json.dumps({'text': content})}\n\n"

        yield "data: [DONE]\n\n"

    return StreamingResponse(llm_stream_generator(), media_type="text/event-stream")
