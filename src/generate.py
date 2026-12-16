"""
Synchronous LLM provider fallback chain: Claude -> GPT -> Gemini -> Ollama (Qwen).
"""

import logging

from src.config import settings

logger = logging.getLogger(__name__)


# shortcut: synchronous non-streaming LLM calls, upgrade to streaming iterators if interactive token latency matters
def generate_rag_response(system_prompt: str, user_prompt: str) -> tuple[str, str]:
    """Routes the prompt through Claude -> GPT -> Gemini -> Ollama and returns (provider, text)."""
    cloud_providers = [
        (settings.anthropic_api_key, "claude", _call_claude),
        (settings.openai_api_key, "gpt", _call_gpt),
        (settings.google_api_key, "gemini", _call_gemini),
    ]

    errors: list[str] = []
    for api_key, name, call_fn in cloud_providers:
        if not api_key:
            continue
        print(f"  Trying LLM provider: {name}", flush=True)
        try:
            return name, call_fn(system_prompt, user_prompt)
        except Exception as exc:
            msg = f"{name}: {exc}"
            errors.append(msg)
            print(f"  [WARN] {msg} — falling back...", flush=True)

    ollama_label = f"ollama ({settings.ollama_model})"
    print(f"  Trying LLM provider: {ollama_label}", flush=True)
    try:
        return ollama_label, _call_ollama(system_prompt, user_prompt)
    except Exception as exc:
        errors.append(f"{ollama_label}: {exc}")
        raise RuntimeError(f"[GENERATE] All LLM providers failed: {' | '.join(errors)}") from exc


def _call_claude(system: str, user: str) -> str:
    from anthropic import Anthropic

    client = Anthropic(
        api_key=settings.anthropic_api_key, timeout=settings.llm_timeout_seconds
    )
    msg = client.messages.create(
        model="claude-3-5-haiku-latest",
        max_tokens=2048,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(block.text for block in msg.content if getattr(block, "text", None))


def _call_gpt(system: str, user: str) -> str:
    from openai import OpenAI

    client = OpenAI(
        api_key=settings.openai_api_key, timeout=settings.llm_timeout_seconds
    )
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return resp.choices[0].message.content or ""


def _call_gemini(system: str, user: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=settings.google_api_key,
        http_options=types.HttpOptions(timeout=settings.llm_timeout_seconds * 1000),
    )
    resp = client.models.generate_content(
        model=settings.gemini_model,
        contents=user,
        config=types.GenerateContentConfig(system_instruction=system),
    )
    return resp.text or ""


def _call_ollama(system: str, user: str) -> str:
    from ollama import Client

    client = Client(host=settings.ollama_host, timeout=settings.llm_timeout_seconds)
    resp = client.chat(
        model=settings.ollama_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return resp["message"]["content"]
