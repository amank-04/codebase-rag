import logging
from typing import AsyncGenerator

from src.core.config import settings
from src.generation.prompt import SYSTEM_PROMPT_TEMPLATE, build_context_string

logger = logging.getLogger(__name__)


async def stream_rag_response(
    query: str, retrieved_payloads: list[dict]
) -> AsyncGenerator[dict, None]:
    """Routes the prompt through the provider priority chain and streams tokens."""
    context = build_context_string(retrieved_payloads)
    system = SYSTEM_PROMPT_TEMPLATE.format(context=context)

    user_prompt = (
        f"User Question: {query}\n\n"
        "CRITICAL REMINDER: You must answer using ONLY the codebase context provided above. "
        "If the codebase context does not explicitly contain the answer, you must reply EXACTLY with: "
        "'I cannot find the answer in the provided codebase context.' Do not invent features."
    )

    providers = [
        (settings.anthropic_api_key, "anthropic", _stream_claude),
        (settings.google_api_key, "google", _stream_gemini),
        (settings.openai_api_key, "openai", _stream_openai),
    ]

    try:
        for api_key, name, stream_fn in providers:
            if api_key:
                logger.info(f"LLM stream started: {name}")
                async for chunk in stream_fn(system, user_prompt):
                    yield chunk
                return

        logger.info(f"LLM stream started: ollama / {settings.ollama_model}")
        async for chunk in _stream_ollama(system, user_prompt):
            yield chunk

    except Exception as e:
        logger.error(f"LLM stream failed: {e}", exc_info=True)
        yield {"message": {"content": f"\n\n**Error:** LLM provider failed. ({e})"}}


async def _stream_claude(system: str, user: str) -> AsyncGenerator[dict, None]:
    from anthropic import AsyncAnthropic

    client = AsyncAnthropic(api_key=settings.anthropic_api_key)
    async with client.messages.stream(
        max_tokens=2048,
        system=system,
        messages=[{"role": "user", "content": user}],
        model="claude-3-5-haiku-latest",
    ) as stream:
        async for text in stream.text_stream:
            yield {"message": {"content": text}}


async def _stream_gemini(system: str, user: str) -> AsyncGenerator[dict, None]:
    import google.generativeai as genai

    genai.configure(api_key=settings.google_api_key)
    model = genai.GenerativeModel("gemini-1.5-flash", system_instruction=system)
    response = await model.generate_content_async(user, stream=True)

    async for chunk in response:
        if chunk.text:
            yield {"message": {"content": chunk.text}}


async def _stream_openai(system: str, user: str) -> AsyncGenerator[dict, None]:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=settings.openai_api_key)
    stream = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        stream=True,
    )

    async for chunk in stream:
        content = chunk.choices[0].delta.content
        if content:
            yield {"message": {"content": content}}


async def _stream_ollama(system: str, user: str) -> AsyncGenerator[dict, None]:
    from ollama import AsyncClient

    client = AsyncClient()
    stream = await client.chat(
        model=settings.ollama_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        stream=True,
    )

    async for chunk in stream:
        yield {"message": {"content": chunk["message"]["content"]}}
