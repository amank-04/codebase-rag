from typing import Generator

from src.core.config import settings
from src.generation.prompt import SYSTEM_PROMPT_TEMPLATE, build_context_string


def stream_rag_response(
    query: str, retrieved_payloads: list[dict]
) -> Generator[dict, None, None]:
    """
    Routes the prompt through a priority chain: Claude -> Gemini -> OpenAI -> Ollama.
    Yields standardized chunks for the Streamlit UI.
    """
    formatted_context = build_context_string(retrieved_payloads)
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=formatted_context)

    enforced_query = (
        f"User Question: {query}\n\n"
        f"CRITICAL REMINDER: You must answer using ONLY the codebase context provided above. "
        f"If the codebase context does not explicitly contain the answer, you must reply EXACTLY with: "
        f"'I cannot find the answer in the provided codebase context.' Do not invent features."
    )

    # Claude (Anthropic)
    if settings.anthropic_api_key:
        yield from _stream_claude(system_prompt, enforced_query)

    # Gemini (Google)
    elif settings.google_api_key:
        yield from _stream_gemini(system_prompt, enforced_query)

    # OpenAI
    elif settings.openai_api_key:
        yield from _stream_openai(system_prompt, enforced_query)

    # Ollama (Local Fallback)
    else:
        yield from _stream_ollama(system_prompt, enforced_query)


# --- Provider Specific Generators ---


def _stream_claude(system: str, user: str):
    import anthropic

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    with client.messages.stream(
        max_tokens=2048,
        system=system,
        messages=[{"role": "user", "content": user}],
        model="claude-3-5-haiku-latest",
    ) as stream:
        for text in stream.text_stream:
            yield {"message": {"content": text}}


def _stream_gemini(system: str, user: str):
    import google.generativeai as genai

    genai.configure(api_key=settings.google_api_key)

    model = genai.GenerativeModel("gemini-1.5-flash", system_instruction=system)
    response = model.generate_content(user, stream=True)

    for chunk in response:
        if chunk.text:
            yield {"message": {"content": chunk.text}}


def _stream_openai(system: str, user: str):
    import openai

    client = openai.OpenAI(api_key=settings.openai_api_key)

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        stream=True,
    )
    for chunk in response:
        content = chunk.choices[0].delta.content
        if content:
            yield {"message": {"content": content}}


def _stream_ollama(system: str, user: str):
    from ollama import chat

    stream = chat(
        model=settings.ollama_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        stream=True,
    )
    for chunk in stream:
        yield {"message": {"content": chunk["message"]["content"]}}
