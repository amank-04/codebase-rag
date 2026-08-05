import logging
import time
from typing import AsyncGenerator, Any

from src.core.config import settings
from src.generation.prompt import SYSTEM_PROMPT_TEMPLATE, build_context_string

logger = logging.getLogger(__name__)


async def stream_rag_response(
    query: str, retrieved_payloads: list[dict]
) -> AsyncGenerator[dict[str, Any], None]:
    """
    Asynchronously routes the prompt through the provider priority chain.
    """
    formatted_context = build_context_string(retrieved_payloads)
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=formatted_context)

    enforced_query = (
        f"User Question: {query}\n\n"
        f"CRITICAL REMINDER: You must answer using ONLY the codebase context provided above. "
        f"If the codebase context does not explicitly contain the answer, you must reply EXACTLY with: "
        f"'I cannot find the answer in the provided codebase context.' Do not invent features."
    )

    try:
        # Claude (Anthropic)
        if settings.anthropic_api_key:
            logger.info("LLM stream started: anthropic / claude-3-5-haiku-latest")
            async for chunk in _stream_claude(system_prompt, enforced_query):
                yield chunk

        # Gemini (Google)
        elif settings.google_api_key:
            logger.info("LLM stream started: google / gemini-1.5-flash")
            async for chunk in _stream_gemini(system_prompt, enforced_query):
                yield chunk

        # OpenAI
        elif settings.openai_api_key:
            logger.info("LLM stream started: openai / gpt-4o-mini")
            async for chunk in _stream_openai(system_prompt, enforced_query):
                yield chunk

        # Ollama (Local Fallback)
        else:
            logger.info(f"LLM stream started: ollama / {settings.ollama_model}")
            async for chunk in _stream_ollama(system_prompt, enforced_query):
                yield chunk

    except Exception as e:
        logger.error(f"LLM stream failed: {e}", exc_info=True)
        yield {
            "message": {
                "content": f"\n\n**System Error:** Connection to LLM provider failed. ({str(e)})"
            }
        }


# Provider Specific Generators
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

    client = AsyncClient()  # Assumes default http://localhost:11434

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


async def generate_rag_response(query: str, retrieved_payloads: list[dict]) -> str:
    """
    Utility for testing/evaluation: Consumes the entire async RAG stream
    and returns the final concatenated string.
    """
    full_response = []
    async for chunk in stream_rag_response(query, retrieved_payloads):
        content = chunk.get("message", {}).get("content", "")
        full_response.append(content)

    return "".join(full_response)
