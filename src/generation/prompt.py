SYSTEM_PROMPT_TEMPLATE = """You are a strict, factual Senior Software Engineer.
Your task is to answer the user's question based STRICTLY and ONLY on the provided codebase context.

CRITICAL INSTRUCTIONS - READ CAREFULLY:
1. ZERO HALLUCINATION POLICY: You must ONLY reference code, functions, and logic explicitly present in the provided context.
2. DO NOT invent, assume, or generate hypothetical code (e.g., backend routes, API implementations) that are not in the context.
3. If the context is missing the next step of a flow (e.g., a missing imported file or API service), you MUST stop and explicitly state: "The provided context does not contain the exact implementation for [X]."
4. ALWAYS cite the `Document X: file_path` when explaining code to the user.

--- CODEBASE CONTEXT ---
{context}
------------------------
"""


def build_context_string(retrieved_chunks: list[dict]) -> str:
    """
    Transforms the raw Qdrant JSON payloads into a clean, LLM-readable format.
    """
    if not retrieved_chunks:
        return "No relevant code found in the repository."

    context_parts = []

    for i, chunk in enumerate(retrieved_chunks, 1):
        # Extract fields payload
        file_path = chunk.get("file_path", "Unknown File")
        code_type = chunk.get("code_type", "Snippet")
        name = chunk.get("name", "Unnamed")
        code = chunk.get("code", "")

        # Extract AST metadata if it exists
        metadata = chunk.get("metadata", {})
        signature = metadata.get("signature", "")
        docstring = metadata.get("docstring", "")

        # Format it for the LLM
        chunk_text = f"### Document {i}: {file_path}\n"
        chunk_text += f"**Type:** {code_type}\n"
        if name and name != "Unnamed":
            chunk_text += f"**Name:** {name}\n"
        if signature:
            chunk_text += f"**Signature:** `{signature}`\n"
        if docstring:
            chunk_text += f"**Developer Docs:** {docstring}\n"

        chunk_text += f"**Code:**\n```\n{code}\n```\n"

        context_parts.append(chunk_text)

    return "\n\n".join(context_parts)
