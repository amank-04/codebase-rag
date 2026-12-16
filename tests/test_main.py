"""Unit tests for the minimal pipeline orchestrator in src/main.py."""

from unittest.mock import patch

from src import main


def test_run_pipeline_returns_not_found_and_skips_llm_when_no_results():
    with patch("src.search.ensure_embed_models") as mock_models, \
         patch("src.ingest.ingest", return_value=("repos/u/r", 5)), \
         patch("src.search.retrieve", return_value=[]), \
         patch("src.generate.generate_rag_response") as mock_llm:
        result = main.run_pipeline("https://github.com/u/r.git", "unrelated query")
        mock_models.assert_called_once()
        mock_llm.assert_not_called()
        assert result.startswith("Not found:")


def test_answer_query_returns_not_found_without_llm():
    with patch("src.ingest.get_username_repo", return_value="repos/u/r"), \
         patch("src.search.retrieve", return_value=[]) as mock_retrieve, \
         patch("src.generate.generate_rag_response") as mock_llm:
        result = main.answer_query("https://github.com/u/r.git", "q")
        assert mock_retrieve.call_args.kwargs["repo_name"] == "repos/u/r"
        mock_llm.assert_not_called()
        assert result["files"] == []
        assert result["answer"].startswith("Not found:")


def test_run_pipeline_builds_prompt_and_calls_llm_on_relevant_results():
    retrieved = [{"file_path": "src/app.py", "score": 0.9, "components_found": "function: run", "code": "def run(): pass"}]
    with patch("src.search.ensure_embed_models"), \
         patch("src.ingest.ingest", return_value=("repos/u/r", 1)), \
         patch("src.search.retrieve", return_value=retrieved), \
         patch("src.generate.generate_rag_response", return_value=("ollama", "Uses run().")) as mock_llm:
        result = main.run_pipeline("https://github.com/u/r.git", "How does run work?")
        assert result == "Uses run()."
        mock_llm.assert_called_once()
