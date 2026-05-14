def consolidate_results(results: list, score_threshold: float = 0.40) -> list[dict]:
    """
    Filters out low-scoring chunks and merges chunks from the same file.
    Chunks within the same file are sorted chronologically by line number.
    """
    merged_docs = {}

    for res in results:
        if res.score < score_threshold:
            continue

        payload = res.payload or {}
        file_path = payload.get("file_path", "Unknown File")

        if file_path not in merged_docs:
            merged_docs[file_path] = {
                "score": res.score,
                "file_path": file_path,
                "components": [],
                "combined_code": [],
            }

        code_type = payload.get("code_type", "chunk")
        name = payload.get("name", "")

        if name:
            merged_docs[file_path]["components"].append(f"{code_type}: {name}")

        metadata = payload.get("metadata", {})
        signature = metadata.get("signature", "")
        docstring = metadata.get("docstring", "")

        line_from = metadata.get("line_from", 0)

        header_parts = [f"// --- {code_type.upper()}: {name} ---"]
        if signature:
            header_parts.append(f"// Signature: {signature}")
        if docstring:
            header_parts.append(f"// Docs: {docstring}")

        header_string = "\n".join(header_parts)
        snippet = f"{header_string}\n{payload.get('code', '')}"

        # Store tuple: (line_number, string_content)
        merged_docs[file_path]["combined_code"].append((line_from, snippet))

    final_list = []
    for data in merged_docs.values():
        # Sort the list of tuples based on line_from
        sorted_snippets = sorted(data["combined_code"], key=lambda x: x)

        print("\n\n", sorted_snippets[0], "\n\n")

        # Extract code snippet
        ordered_code_strings = [item[1] for item in sorted_snippets]

        final_list.append(
            {
                "score": data["score"],
                "file_path": data["file_path"],
                "components_found": ", ".join(data["components"]),
                "code": "\n\n".join(ordered_code_strings),
            }
        )

    # Re-sort the final list by score (descending)
    return sorted(final_list, key=lambda x: x["score"], reverse=True)
