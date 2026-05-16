from ollama import chat

from src.core.config import settings
from src.generation.prompt import SYSTEM_PROMPT_TEMPLATE, build_context_string


def stream_rag_response(query: str, retrieved_payloads: list[dict]):
    """Yields chunks of the LLM response for UI streaming."""
    formatted_context = build_context_string(retrieved_payloads)
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=formatted_context)

    enforced_query = (
        f"User Question: {query}\n\n"
        f"CRITICAL REMINDER: You must answer using ONLY the codebase context provided above. "
        f"If the codebase context does not explicitly contain the answer, you must reply EXACTLY with: "
        f"'I cannot find the answer in the provided codebase context.' Do not invent features."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": enforced_query},
    ]

    return chat(
        model=settings.ollama_model,
        messages=messages,
        stream=True,
    )


def generate_rag_response(query: str, retrieved_payloads: list[dict]):
    """
    Executes the final RAG generation step using a local Ollama model.
    """
    # Format the database payloads into a readable string
    formatted_context = build_context_string(retrieved_payloads)

    # Inject the context into the System Prompt
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=formatted_context)

    enforced_query = (
        f"User Question: {query}\n\n"
        f"CRITICAL REMINDER: You must answer using ONLY the codebase context provided above. "
        f"If the codebase context does not explicitly contain the answer, you must reply EXACTLY with: "
        f"'I cannot find the answer in the provided codebase context.' Do not invent features."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": enforced_query},
    ]

    print(f"\n🤖 LLM ({settings.ollama_model}) is thinking...\n" + "-" * 50)

    # Stream the inference
    try:
        stream = chat(
            model=settings.ollama_model,
            messages=messages,
            stream=True,
        )

        for chunk in stream:
            print(chunk["message"]["content"], end="", flush=True)

    except Exception as e:
        print(f"\n[Error communicating with Ollama]: {e}")
        print("Ensure the Ollama service is running and the model is pulled.")

    print("\n" + "-" * 50)
