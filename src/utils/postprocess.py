def consolidate_results(results: list, score_threshold: float = 0.40) -> list[dict]:
    """
    Filters out low-scoring chunks and merges chunks from the same file.
    """
    merged_docs = {}

    for res in results:
        # filter out low relevance scores
        if res.score < score_threshold:
            continue

        payload = res.payload or {}
        file_path = payload.get("file_path", "Unknown File")

        # froup by file path
        if file_path not in merged_docs:
            merged_docs[file_path] = {
                "score": res.score,
                "file_path": file_path,
                "components": [],
                "combined_code": [],
            }

        # Track the specific methods/classes found
        code_type = payload.get("code_type", "chunk")
        name = payload.get("name", "")

        if name:
            merged_docs[file_path]["components"].append(f"{code_type}: {name}")

        # Format the snippet so the LLM knows what it's looking at
        snippet = f"// --- {code_type.upper()}: {name} ---\n{payload.get('code', '')}"
        merged_docs[file_path]["combined_code"].append(snippet)

    # convert the dictionary to list
    final_list = []
    for data in merged_docs.values():
        final_list.append(
            {
                "score": data["score"],
                "file_path": data["file_path"],
                "components_found": ", ".join(data["components"]),
                "code": "\n\n".join(data["combined_code"]),
            }
        )

    return final_list
