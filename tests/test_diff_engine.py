"""Unit tests for delta computation."""

from src.ingest import compute_delta


def _make_file(path: str, sha: str) -> dict:
    return {"file_path": path, "sha256": sha, "content": "", "language": "python"}


class TestComputeDelta:
    def test_all_new_files(self):
        incoming = [_make_file("a.py", "aaa"), _make_file("b.py", "bbb")]
        to_process, to_purge = compute_delta("repo", incoming, existing_states={})
        assert len(to_process) == 2
        assert to_purge == []

    def test_no_changes(self):
        incoming = [_make_file("a.py", "aaa"), _make_file("b.py", "bbb")]
        to_process, to_purge = compute_delta(
            "repo", incoming, existing_states={"a.py": "aaa", "b.py": "bbb"}
        )
        assert to_process == []
        assert to_purge == []

    def test_modified_file(self):
        incoming = [_make_file("a.py", "new_hash")]
        to_process, to_purge = compute_delta(
            "repo", incoming, existing_states={"a.py": "old_hash"}
        )
        assert len(to_process) == 1
        assert "a.py" in to_purge

    def test_deleted_file(self):
        incoming = [_make_file("a.py", "aaa")]
        to_process, to_purge = compute_delta(
            "repo", incoming, existing_states={"a.py": "aaa", "b.py": "bbb"}
        )
        assert to_process == []
        assert "b.py" in to_purge

    def test_mixed_changes(self):
        existing = {"keep.py": "same", "modify.py": "old", "delete.py": "del"}
        incoming = [
            _make_file("keep.py", "same"),
            _make_file("modify.py", "new"),
            _make_file("new.py", "fresh"),
        ]
        to_process, to_purge = compute_delta("repo", incoming, existing_states=existing)
        process_paths = [f["file_path"] for f in to_process]
        assert "modify.py" in process_paths
        assert "new.py" in process_paths
        assert "keep.py" not in process_paths
        assert "modify.py" in to_purge
        assert "delete.py" in to_purge
