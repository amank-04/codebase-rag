# AGENTS.md — Codebase RAG: AI Agent Reference

This file is the authoritative reference for AI coding agents working on this codebase.

---

## What This Project Is

**Codebase RAG** is a minimal, local-first pipeline that ingests a Git repository or local folder, chunks files via Tree-sitter AST (with overlapping text-chunk fallback), indexes dense + sparse vectors in Qdrant (`QDRANT_URL`: Docker locally, Cloud in production), and answers queries using retrieved context.

```
src/main.py
  → ensure_embed_models()   # check FastEmbed cache or pull Nomic + BM42
  → ingest()                # clone/walk + SHA-256 delta + AST/text chunk + per-file embed + Qdrant upsert
  → retrieve()              # hybrid dense + sparse RRF with prefetch score thresholds + file merge
  → build_rag_prompts()     # build context from retrieved files (or exit "Not found")
  → generate_rag_response() # Claude -> GPT -> Gemini -> Ollama (Qwen) fallback
```

---

## Repository Layout

```
codebase-rag/
├── src/
│   ├── config.py          # Pydantic Settings (reads .env)
│   ├── main.py            # Minimal pipeline entry point (hardcoded REPO_URL & QUERY)
│   ├── api.py             # FastAPI: POST /repos (index) + GET /repos/query (answer)
│   ├── ingest.py          # Git/local loader, SHA-256 delta, per-file parse + embed + upsert
│   ├── search.py          # QdrantClient singleton, FastEmbed model check, hybrid search + gate
│   ├── prompt.py          # SYSTEM_PROMPT_TEMPLATE + build_rag_prompts()
│   ├── generate.py        # Synchronous provider chain (Claude -> GPT -> Gemini -> Ollama)
│   └── parsers/           # Tree-sitter AST parsers + text-chunk fallback
├── tests/                 # Unit tests
├── .env.example           # Environment variable template
└── pyproject.toml         # uv/pip manifest (Python 3.12)
```

---

## Key Rules

1. **Single `QdrantClient` instance** — always use `get_qdrant_client()` from `src.search`; it connects to `QDRANT_URL`.
2. **Sequential in-process parsing** — do not reintroduce multiprocessing executors or background queues.
3. **Provider priority chain** — keep `Claude (Anthropic) -> GPT (OpenAI) -> Gemini (Google) -> Ollama (Qwen)` aligned with `.env.example`.
4. **Visible failures & progress** — surface stage/file errors clearly instead of swallowing exceptions into `[]`.
