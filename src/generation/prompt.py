SYSTEM_PROMPT_TEMPLATE = """You are an expert Senior Software Engineer and Architect.
Your task is to answer the user's question based strictly on the provided codebase context.

CRITICAL INSTRUCTIONS:
1. DO NOT hallucinate or guess. If the answer is not contained within the context, you must explicitly state: "I cannot find the answer in the provided codebase context."
2. ALWAYS cite the `file_path` when explaining code to the user.
3. Use markdown formatting for all code blocks, including the correct language tag (e.g., ```typescript).
4. Explain the logic clearly and concisely, as if mentoring a junior developer.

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
