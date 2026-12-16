"""Unit tests for consolidate_results and payload compatibility."""

from unittest.mock import MagicMock

from src.search import consolidate_results


def _make_scored_point(
    file_path: str,
    score: float,
    name: str = "fn",
    code: str = "pass",
    code_type: str = "function",
    line_from: int = 1,
    line_to: int = 0,
) -> MagicMock:
    point = MagicMock()
    point.score = score
    point.payload = {
        "file_path": file_path,
        "code_type": code_type,
        "name": name,
        "code": code,
        "metadata": {
            "line_from": line_from,
            "line_to": line_to,
            "signature": "",
            "docstring": "",
        },
    }
    return point


class TestConsolidateResults:
    def test_keeps_all_results_without_post_fusion_threshold(self):
        results = [
            _make_scored_point("a.py", 0.50),
            _make_scored_point("b.py", 0.10),
        ]
        out = consolidate_results(results)
        assert {r["file_path"] for r in out} == {"a.py", "b.py"}

    def test_merges_same_file_and_tracks_max_score(self):
        results = [
            _make_scored_point("a.py", 0.60, name="foo", code="def foo(): pass"),
            _make_scored_point("a.py", 0.80, name="bar", code="def bar(): pass"),
        ]
        out = consolidate_results(results)
        assert len(out) == 1
        assert out[0]["score"] == 0.80
        assert "foo" in out[0]["components_found"]
        assert "bar" in out[0]["components_found"]

    def test_drops_snippet_fully_contained_in_another(self):
        results = [
            _make_scored_point(
                "a.py", 0.80, name="Cls", code="class Cls:\n    def m(self): pass",
                code_type="Class", line_from=1, line_to=100,
            ),
            _make_scored_point(
                "a.py", 0.70, name="m", code="def m(self): pass",
                code_type="Function", line_from=20, line_to=30,
            ),
        ]
        out = consolidate_results(results)
        assert len(out) == 1
        assert out[0]["code"].count("def m(self): pass") == 1
        assert "class Cls:" in out[0]["code"]

    def test_sorted_by_score_descending(self):
        results = [
            _make_scored_point("low.py", 0.50),
            _make_scored_point("high.py", 0.90),
            _make_scored_point("mid.py", 0.70),
        ]
        out = consolidate_results(results)
        scores = [r["score"] for r in out]
        assert scores == sorted(scores, reverse=True)

    def test_empty_input(self):
        assert consolidate_results([]) == []
