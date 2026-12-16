"""Unit tests for the FastAPI repo/query routes."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def test_add_repo_indexes_remote_url():
    with patch("src.api.ingest.ingest", return_value=("repos/u/r", 12)) as mock_ingest:
        response = client.post("/repos", json={"repo_url": "https://github.com/u/r.git"})
    assert response.status_code == 201
    assert response.json() == {"repo_name": "repos/u/r", "chunks_built": 12}
    mock_ingest.assert_called_once_with("https://github.com/u/r.git")


def test_add_repo_rejects_local_path():
    response = client.post("/repos", json={"repo_url": "/etc"})
    assert response.status_code == 400


def test_add_repo_maps_failure_to_500():
    with patch("src.api.ingest.ingest", side_effect=RuntimeError("clone failed")):
        response = client.post("/repos", json={"repo_url": "https://github.com/u/r.git"})
    assert response.status_code == 500
    assert "clone failed" in response.json()["detail"]


def test_query_returns_answer_for_indexed_repo():
    answer = {
        "repo_name": "repos/u/r",
        "files": ["src/auth.py"],
        "provider": "gemini",
        "answer": "Auth uses a JWT middleware.",
    }
    with patch("src.api.answer_query", return_value=answer) as mock_query:
        response = client.get(
            "/repos/query",
            params={"repo_url": "https://github.com/u/r.git", "query": "How does auth work?"},
        )
    assert response.status_code == 200
    assert response.json() == answer
    mock_query.assert_called_once_with(
        "https://github.com/u/r.git", "How does auth work?"
    )


def test_query_returns_not_found_answer():
    answer = {
        "repo_name": "repos/u/r",
        "files": [],
        "provider": None,
        "answer": "Not found: no relevant code matched the query.",
    }
    with patch("src.api.answer_query", return_value=answer):
        response = client.get(
            "/repos/query",
            params={"repo_url": "https://github.com/u/r.git", "query": "unrelated"},
        )
    assert response.status_code == 200
    assert response.json()["files"] == []
    assert response.json()["answer"].startswith("Not found:")


def test_query_maps_failure_to_502():
    with patch("src.api.answer_query", side_effect=RuntimeError("all providers failed")):
        response = client.get(
            "/repos/query",
            params={"repo_url": "https://github.com/u/r.git", "query": "q"},
        )
    assert response.status_code == 502
    assert "all providers failed" in response.json()["detail"]


def test_query_requires_params():
    response = client.get("/repos/query", params={"repo_url": "https://github.com/u/r.git"})
    assert response.status_code == 422
