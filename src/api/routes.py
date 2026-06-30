import json
import os

from celery.result import AsyncResult
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.api.models import RepoIngestRequest
from src.core.logger import get_logger
from src.generation.llm import stream_rag_response
from src.ingestion.indexer import retrieve_hybrid
from src.ingestion.loader import get_username_repo
from src.ingestion.rerank import CrossEncoderReranker
from src.main import add_new_repo
from src.utils.postprocess import consolidate_results
from src.workers.celery import celery_app
from src.workers.tasks import ingest_repository_task

router = APIRouter()
REPO_DB_FILE = "data/indexed_repos.json"
logger = get_logger(__name__)
reranker = CrossEncoderReranker()


def get_indexed_repos() -> list[dict[str, str]]:
    if not os.path.exists(REPO_DB_FILE):
        return []
    try:
        with open(REPO_DB_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return []


class Message(BaseModel):
    role: str
    content: str


class VercelChatRequest(BaseModel):
    messages: list[Message]
    repo_name: str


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


@router.post("/v1/repos", response_model=dict, status_code=202)
async def ingest_repository(request: RepoIngestRequest):
    """Dispatches the codebase ingestion job to the Celery worker queue."""
    repo_name = get_username_repo(request.target)

    existing = get_indexed_repos()
    if any(r["name"] == repo_name for r in existing):
        return {"name": repo_name, "status": "already_indexed"}

    # Dispatch to Redis queue
    task = ingest_repository_task.delay(request.target)

    return {
        "name": repo_name,
        "target": request.target,
        "status": "indexing_queued",
        "task_id": task.id,
    }


@router.get("/v1/repos/task/{task_id}")
async def get_task_status(task_id: str):
    """Allows the frontend to poll the live status of the ingestion job."""
    task_result = AsyncResult(task_id, app=celery_app)

    response = {
        "task_id": task_id,
        "state": task_result.state,
    }

    if task_result.state == "PROCESSING":
        response["meta"] = task_result.info
    elif task_result.state == "FAILURE":
        response["error"] = str(task_result.result)

    return response


@router.get("/v1/repos")
async def list_repositories():
    """Returns all successfully indexed codebases."""
    return {"repositories": get_indexed_repos()}


class RetrievalRequest(BaseModel):
    query: str
    repo_name: str


@router.post("/v1/retrieve")
async def extract_raw_vectors(request: RetrievalRequest):
    """Returns raw structured payloads for verification directly inside the UI panel."""
    try:
        raw_results = retrieve_hybrid(
            query=request.query, repo_name=request.repo_name, limit=10
        )
        consolidated = consolidate_results(raw_results, score_threshold=0.10)

        # Transform back to the frontend schema signature
        formatted_snippets = [
            {
                "id": doc.get("id", "none"),
                "file_path": doc.get("file_path", "unknown"),
                "language": doc.get("lang", "text"),
                "code_snippet": doc.get("code", ""),
                "score": doc.get(
                    "score", 0.0
                ),  # Ensure your consolidate method retains distance bounds
            }
            for doc in consolidated
        ]
        return {"results": formatted_snippets}
    except Exception as e:
        logger.error("direct_retrieval_endpoint_failed", error=str(e))
        raise HTTPException(
            status_code=500, detail="Failed to run internal search vector extraction."
        )


@router.post("/v1/chat")
async def chat_with_codebase(request: VercelChatRequest):
    """Streams token blocks directly optimized for Vercel AI SDK useChat hooks."""
    if not request.messages:
        raise HTTPException(status_code=400, detail="No messages provided.")

    latest_user_message = request.messages[-1]
    if latest_user_message.role != "user":
        raise HTTPException(
            status_code=400, detail="Last message must be from user branch."
        )

    query = latest_user_message.content

    # Verify target registry contains indexed repository
    existing = get_indexed_repos()
    if not any(r["name"] == request.repo_name for r in existing):
        raise HTTPException(
            status_code=404, detail="Target repository context not built."
        )

    try:
        raw_results = retrieve_hybrid(
            query=query, repo_name=request.repo_name, limit=25
        )
        consolidated = consolidate_results(raw_results, score_threshold=0.10)
    except Exception as e:
        logger.error("hybrid_retrieval_failed", error=str(e))
        raise HTTPException(status_code=500, detail="Context alignment failed.")

    async def text_stream_generator():
        try:
            if not consolidated:
                yield "I cannot find contextual references for that file structure in the vector collection."
                return

            stream = stream_rag_response(query=query, retrieved_payloads=consolidated)
            async for chunk in stream:
                content = chunk.get("message", {}).get("content", "")
                if content:
                    yield content
        except Exception as e:
            logger.error("streaming_runtime_error", error=str(e))
            yield f"\n[Streaming Exception Encountered: {str(e)}]"

    return StreamingResponse(text_stream_generator(), media_type="text/plain")
