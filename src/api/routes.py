import json
import logging
import os

from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.api.models import RepoIngestRequest
from src.generation.llm import stream_rag_response
from src.ingestion.indexer import retrieve_hybrid
from src.ingestion.loader import get_username_repo
from src.main import add_new_repo
from src.utils.postprocess import consolidate_results

router = APIRouter()
REPO_DB_FILE = "data/indexed_repos.json"
logger = logging.getLogger(__name__)

# Simple in-memory status tracker (replaces Celery task polling)
_ingestion_status: dict[str, str] = {}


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
        _ingestion_status[repo_name] = "processing"
        add_new_repo(target)

        repos = get_indexed_repos()
        if not any(r["name"] == repo_name for r in repos):
            repos.append({"name": repo_name, "target": target})
            os.makedirs(os.path.dirname(REPO_DB_FILE), exist_ok=True)
            with open(REPO_DB_FILE, "w") as f:
                json.dump(repos, f)

        _ingestion_status[repo_name] = "completed"
    except Exception as e:
        logger.error(f"Background ingest failed for {repo_name}: {e}")
        _ingestion_status[repo_name] = f"failed: {e}"


@router.post("/v1/repos", response_model=dict, status_code=202)
async def ingest_repository(
    request: RepoIngestRequest, background_tasks: BackgroundTasks
):
    """Dispatches the codebase ingestion job as a FastAPI background task."""
    repo_name = get_username_repo(request.target)

    existing = get_indexed_repos()
    if any(r["name"] == repo_name for r in existing):
        return {"name": repo_name, "status": "already_indexed"}

    # Dispatch via FastAPI BackgroundTasks (replaces Celery)
    background_tasks.add_task(_background_ingest_task, request.target, repo_name)
    _ingestion_status[repo_name] = "queued"

    return {
        "name": repo_name,
        "target": request.target,
        "status": "indexing_queued",
    }


@router.get("/v1/repos/status/{repo_name:path}")
async def get_ingestion_status(repo_name: str):
    """Check the status of an ingestion job by repo name."""
    status = _ingestion_status.get(repo_name, "unknown")
    return {"repo_name": repo_name, "status": status}


@router.get("/v1/repos")
async def list_repositories():
    """Returns all successfully indexed codebases."""
    return {"repositories": get_indexed_repos()}


class RetrievalRequest(BaseModel):
    query: str
    repo_name: str


@router.post("/v1/retrieve")
async def extract_raw_vectors(request: RetrievalRequest):
    """Returns raw structured payloads for verification."""
    try:
        raw_results = retrieve_hybrid(
            query=request.query, repo_name=request.repo_name, limit=10
        )
        consolidated = consolidate_results(raw_results, score_threshold=0.10)

        formatted_snippets = [
            {
                "id": doc.get("id", "none"),
                "file_path": doc.get("file_path", "unknown"),
                "language": doc.get("lang", "text"),
                "code_snippet": doc.get("code", ""),
                "score": doc.get("score", 0.0),
            }
            for doc in consolidated
        ]
        return {"results": formatted_snippets}
    except Exception as e:
        logger.error(f"Retrieval endpoint failed: {e}")
        raise HTTPException(
            status_code=500, detail="Failed to run search vector extraction."
        )


@router.post("/v1/chat")
async def chat_with_codebase(request: VercelChatRequest):
    """Streams token blocks for chat interface."""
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
        logger.error(f"Hybrid retrieval failed: {e}")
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
            logger.error(f"Streaming runtime error: {e}")
            yield f"\n[Streaming Exception Encountered: {str(e)}]"

    return StreamingResponse(text_stream_generator(), media_type="text/plain")
