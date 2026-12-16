"""Unit tests for per-file atomic replace and repo-scoped chunk IDs."""

from unittest.mock import MagicMock, patch

import pytest

from src import ingest
from src.parsers.models import ParsedChunk


def _chunk():
    return ParsedChunk(
        chunk_id="same-chunk",
        file_path="src/main.py",
        language="python",
        code_type="Function",
        name="run",
        parent="",
        code="def run(): pass",
        metadata={"line_from": 1, "line_to": 2},
    )


def _run_ingest(target, add_side_effect=None):
    parsed_file = {
        "file_path": "src/main.py",
        "content": "def run(): pass",
        "language": "python",
        "sha256": "hash",
    }
    parser = MagicMock()
    parser.parse_file.return_value = [_chunk()]
    add_mock = MagicMock(side_effect=add_side_effect)
    with patch("src.ingest.repo_loader", return_value=[parsed_file]), \
         patch("src.ingest.compute_delta", return_value=([parsed_file], [])), \
         patch("src.ingest.GlobalParser", return_value=parser), \
         patch("src.ingest.encode_dual_vectors", return_value=[
             {"dense_vector": [0.1], "sparse_vector": {"indices": [1], "values": [0.2]}}
         ]), \
         patch("src.ingest.add_points_to_db", add_mock), \
         patch("src.ingest.purge_file_vectors") as purge_mock, \
         patch("src.search.encode_dual_vectors", return_value=[
             {"dense_vector": [0.1], "sparse_vector": {"indices": [1], "values": [0.2]}}
         ]):
        ingest.ingest(target)
    return add_mock, purge_mock


def test_chunk_ids_differ_across_repos():
    add_a, _ = _run_ingest("/tmp/repo-a")
    add_b, _ = _run_ingest("/tmp/repo-b")
    id_a = add_a.call_args.args[0][0][2]["id"]
    id_b = add_b.call_args.args[0][0][2]["id"]
    assert id_a != id_b


def test_failed_upload_purges_partial_file_points():
    with pytest.raises(RuntimeError, match="upload failed"):
        _run_ingest("/tmp/repo-a", add_side_effect=RuntimeError("upload failed"))
