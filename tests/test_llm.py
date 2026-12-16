"""Unit tests for the synchronous LLM provider chain (Claude -> GPT -> Gemini -> Ollama)."""

from unittest.mock import patch
import pytest

from src.config import settings
from src.generate import generate_rag_response


def test_provider_priority_claude_first():
    with patch.object(settings, "anthropic_api_key", "sk-ant"), \
         patch.object(settings, "openai_api_key", "sk-openai"), \
         patch.object(settings, "google_api_key", "sk-gem"), \
         patch("src.generate._call_claude", return_value="claude answer") as mock_claude, \
         patch("src.generate._call_gpt") as mock_gpt:
        provider, answer = generate_rag_response("sys", "usr")
        assert provider == "claude"
        assert answer == "claude answer"
        mock_claude.assert_called_once_with("sys", "usr")
        mock_gpt.assert_not_called()


def test_provider_gpt_before_gemini():
    with patch.object(settings, "anthropic_api_key", None), \
         patch.object(settings, "openai_api_key", "sk-openai"), \
         patch.object(settings, "google_api_key", "sk-gem"), \
         patch("src.generate._call_gpt", return_value="gpt answer") as mock_gpt, \
         patch("src.generate._call_gemini") as mock_gemini:
        provider, answer = generate_rag_response("sys", "usr")
        assert provider == "gpt"
        assert answer == "gpt answer"
        mock_gpt.assert_called_once_with("sys", "usr")
        mock_gemini.assert_not_called()


def test_fallback_on_cloud_error_to_gemini_then_ollama():
    with patch.object(settings, "anthropic_api_key", "sk-ant"), \
         patch.object(settings, "openai_api_key", "sk-openai"), \
         patch.object(settings, "google_api_key", "sk-gem"), \
         patch("src.generate._call_claude", side_effect=RuntimeError("rate limit")), \
         patch("src.generate._call_gpt", side_effect=RuntimeError("timeout")), \
         patch("src.generate._call_gemini", return_value="gemini rescue"):
        provider, answer = generate_rag_response("sys", "usr")
        assert provider == "gemini"
        assert answer == "gemini rescue"


def test_all_providers_fail_raises_clearly():
    with patch.object(settings, "anthropic_api_key", None), \
         patch.object(settings, "openai_api_key", None), \
         patch.object(settings, "google_api_key", None), \
         patch("src.generate._call_ollama", side_effect=ConnectionError("connection refused")):
        with pytest.raises(RuntimeError, match="All LLM providers failed"):
            generate_rag_response("sys", "usr")
