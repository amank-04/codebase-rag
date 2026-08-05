def consolidate_results(results: list, score_threshold: float = 0.40) -> list[dict]:
    """Filters low-scoring chunks and merges per-file, sorted by line number."""
    merged = {}

    for res in results:
        if res.score < score_threshold:
            continue

        payload = res.payload or {}
        file_path = payload.get("file_path", "Unknown File")

        if file_path not in merged:
            merged[file_path] = {
                "score": res.score,
                "file_path": file_path,
                "components": [],
                "snippets": [],
            }

        code_type = payload.get("code_type", "chunk")
        name = payload.get("name", "")

        if name:
            merged[file_path]["components"].append(f"{code_type}: {name}")

        metadata = payload.get("metadata", {})
        line_from = metadata.get("line_from", 0)

        header = f"// --- {code_type.upper()}: {name} ---"
        if metadata.get("signature"):
            header += f"\n// Signature: {metadata['signature']}"
        if metadata.get("docstring"):
            header += f"\n// Docs: {metadata['docstring']}"

        merged[file_path]["snippets"].append(
            (line_from, f"{header}\n{payload.get('code', '')}")
        )

    return sorted(
        [
            {
                "score": data["score"],
                "file_path": data["file_path"],
                "components_found": ", ".join(data["components"]),
                "code": "\n\n".join(s[1] for s in sorted(data["snippets"])),
            }
            for data in merged.values()
        ],
        key=lambda x: x["score"],
        reverse=True,
    )
