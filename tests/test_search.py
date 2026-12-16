"""Unit tests for hybrid retrieval prefetch gates and collection setup."""

from unittest.mock import MagicMock, patch

import pytest

from src.search import _ensure_collection_internal, retrieve


def test_retrieve_uses_prefetch_thresholds_and_keeps_low_fusion_scores():
    client = MagicMock()
    client.collection_exists.return_value = True
    point = MagicMock()
    point.score = 0.05
    point.payload = {
        "file_path": "a.py",
        "code_type": "function",
        "name": "fn",
        "code": "def fn(): pass",
        "metadata": {"line_from": 1, "line_to": 2},
    }
    client.query_points.return_value.points = [point]

    with patch("src.search.get_qdrant_client", return_value=client), \
         patch("src.search.encode_hybrid_query", return_value={
             "dense": [0.1],
             "sparse": {"indices": [1], "values": [0.2]},
         }), \
         patch("src.search.settings.dense_score_threshold", 0.55), \
         patch("src.search.settings.sparse_score_threshold", 0.15):
        results = retrieve(query="q", repo_name="repos/u/r")

    assert len(results) == 1
    assert results[0]["file_path"] == "a.py"
    kwargs = client.query_points.call_args.kwargs
    assert kwargs["prefetch"][0].score_threshold == 0.55
    assert kwargs["prefetch"][1].score_threshold == 0.15


def test_payload_index_failure_raises():
    client = MagicMock()
    client.collection_exists.return_value = False
    client.create_payload_index.side_effect = RuntimeError("forbidden")

    with pytest.raises(RuntimeError, match="Failed creating payload index"):
        _ensure_collection_internal(client, "codebase")
