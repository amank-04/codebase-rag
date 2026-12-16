import threading

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from src import ingest
from src.main import answer_query

app = FastAPI(title="Codebase RAG")

_lock = threading.Lock()


class IngestRequest(BaseModel):
    repo_url: str


def _require_remote_url(repo_url: str) -> None:
    if not repo_url.startswith(("http://", "https://", "git@")):
        raise HTTPException(
            status_code=400, detail="repo_url must be a remote Git URL"
        )


@app.post("/repos", status_code=201)
def add_repo(request: IngestRequest) -> dict:
    """Clones/parses a remote repo and indexes it in Qdrant."""
    _require_remote_url(request.repo_url)
    try:
        with _lock:
            repo_name, total_chunks = ingest.ingest(request.repo_url)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"repo_name": repo_name, "chunks_built": total_chunks}


@app.get("/repos/query")
def query_repo(
    repo_url: str = Query(min_length=1),
    query: str = Query(min_length=1),
) -> dict:
    """Answers a query from an already indexed repository."""
    _require_remote_url(repo_url)
    try:
        with _lock:
            return answer_query(repo_url, query)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
