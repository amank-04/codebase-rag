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
logger = logging.getLogger(__name__)

REPO_DB_FILE = "data/indexed_repos.json"
_ingestion_status: dict[str, str] = {}


# --- Repo DB Helpers ---

def _load_repos() -> list[dict[str, str]]:
    if not os.path.exists(REPO_DB_FILE):
        return []
    try:
        with open(REPO_DB_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return []


def _save_repo(repo_name: str, target: str):
    repos = _load_repos()
    if not any(r["name"] == repo_name for r in repos):
        repos.append({"name": repo_name, "target": target})
        os.makedirs(os.path.dirname(REPO_DB_FILE), exist_ok=True)
        with open(REPO_DB_FILE, "w") as f:
            json.dump(repos, f)


# --- Request Models ---

class ChatRequest(BaseModel):
    messages: list[dict]
    repo_name: str


class RetrievalRequest(BaseModel):
    query: str
    repo_name: str


# --- Background Task ---

def _background_ingest(target: str, repo_name: str):
    try:
        _ingestion_status[repo_name] = "processing"
        add_new_repo(target)
        _save_repo(repo_name, target)
        _ingestion_status[repo_name] = "completed"
    except Exception as e:
        logger.error(f"Ingestion failed for {repo_name}: {e}")
        _ingestion_status[repo_name] = f"failed: {e}"


# --- Endpoints ---

@router.post("/v1/repos", status_code=202)
async def ingest_repository(request: RepoIngestRequest, background_tasks: BackgroundTasks):
    """Queues a repository for ingestion."""
    repo_name = get_username_repo(request.target)

    if any(r["name"] == repo_name for r in _load_repos()):
        return {"name": repo_name, "status": "already_indexed"}

    background_tasks.add_task(_background_ingest, request.target, repo_name)
    _ingestion_status[repo_name] = "queued"

    return {"name": repo_name, "target": request.target, "status": "indexing_queued"}


@router.get("/v1/repos/status/{repo_name:path}")
async def get_ingestion_status(repo_name: str):
    """Returns the current ingestion status for a repo."""
    return {"repo_name": repo_name, "status": _ingestion_status.get(repo_name, "unknown")}


@router.get("/v1/repos")
async def list_repositories():
    """Returns all indexed repositories."""
    return {"repositories": _load_repos()}


@router.post("/v1/retrieve")
async def retrieve_code(request: RetrievalRequest):
    """Returns raw hybrid search results."""
    try:
        raw = retrieve_hybrid(query=request.query, repo_name=request.repo_name, limit=10)
        consolidated = consolidate_results(raw, score_threshold=0.10)

        return {"results": [
            {
                "file_path": doc.get("file_path", "unknown"),
                "code_snippet": doc.get("code", ""),
                "score": doc.get("score", 0.0),
            }
            for doc in consolidated
        ]}
    except Exception as e:
        logger.error(f"Retrieval failed: {e}")
        raise HTTPException(status_code=500, detail="Search failed.")


@router.post("/v1/chat")
async def chat_with_codebase(request: ChatRequest):
    """Streams an LLM response grounded in the indexed codebase."""
    if not request.messages:
        raise HTTPException(status_code=400, detail="No messages provided.")

    last_msg = request.messages[-1]
    if last_msg.get("role") != "user":
        raise HTTPException(status_code=400, detail="Last message must be from user.")

    query = last_msg["content"]

    if not any(r["name"] == request.repo_name for r in _load_repos()):
        raise HTTPException(status_code=404, detail="Repository not indexed.")

    try:
        raw = retrieve_hybrid(query=query, repo_name=request.repo_name, limit=25)
        consolidated = consolidate_results(raw, score_threshold=0.10)
    except Exception as e:
        logger.error(f"Retrieval failed: {e}")
        raise HTTPException(status_code=500, detail="Context retrieval failed.")

    async def stream():
        if not consolidated:
            yield "No relevant code found in the indexed repository."
            return
        async for chunk in stream_rag_response(query=query, retrieved_payloads=consolidated):
            content = chunk.get("message", {}).get("content", "")
            if content:
                yield content

    return StreamingResponse(stream(), media_type="text/plain")
