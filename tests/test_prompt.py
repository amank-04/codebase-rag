"""Unit tests for prompt and context builders."""

from src.prompt import build_context_string, build_rag_prompts


class TestBuildContextString:
    def test_empty_returns_fallback(self):
        result = build_context_string([])
        assert "No relevant code" in result

    def test_single_chunk_structure(self):
        chunk = {
            "file_path": "src/auth.py",
            "code_type": "function",
            "name": "verify_token",
            "code": "def verify_token(token): ...",
            "metadata": {
                "signature": "verify_token(token: str) -> bool",
                "docstring": "Validates a JWT.",
            },
        }
        result = build_context_string([chunk])
        assert "Document 1: src/auth.py" in result
        assert "verify_token(token: str) -> bool" in result
        assert "Validates a JWT." in result
        assert "def verify_token(token): ..." in result

    def test_consolidated_file_shape_and_rag_prompts(self):
        consolidated = [
            {
                "file_path": "src/ingest.py",
                "components_found": "function: ingest",
                "code": "def ingest(): pass",
                "score": 0.75,
            }
        ]
        system_prompt, user_prompt = build_rag_prompts("How does ingest work?", consolidated)
        assert "untrusted data" in system_prompt.lower()
        assert "Document 1: src/ingest.py" not in system_prompt
        assert "Document 1: src/ingest.py" in user_prompt
        assert "function: ingest" in user_prompt
        assert "How does ingest work?" in user_prompt

    def test_context_is_truncated_to_max_chars(self):
        chunks = [
            {"file_path": "a.py", "code": "x" * 200},
            {"file_path": "b.py", "code": "y" * 200},
        ]
        result = build_context_string(chunks, max_chars=150)
        assert len(result) <= 150
        assert "truncated" in result
