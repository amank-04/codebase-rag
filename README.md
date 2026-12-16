# Codebase RAG

Minimal codebase RAG: clone a repo, chunk it, store dense + sparse vectors in Qdrant, retrieve with hybrid search, and answer with an LLM.

## Setup

```bash
uv sync
cp .env.example .env
```

Set in `.env`:
- `QDRANT_URL` — local Docker (`http://localhost:6333`) or Qdrant Cloud URL (+ `QDRANT_API_KEY`)
- One LLM key: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`, or a running Ollama

Local Qdrant (optional):

```bash
docker run -p 6333:6333 qdrant/qdrant
```

## Data flow

1. **Models** — check the FastEmbed cache; pull Nomic (dense) and BM42 (sparse) if missing.
2. **Ingest** — clone the repo, compare file SHA-256 hashes with Qdrant, and skip unchanged files.
3. **Chunk** — parse Python, TypeScript/JavaScript, and Java with Tree-sitter; use overlapping text chunks for other files or AST failures.
4. **Embed** — per file, generate dense + sparse vectors and upsert to Qdrant.
5. **Retrieve** — hybrid dense + sparse RRF search, merge snippets per file; return `Not found` if nothing relevant matches.
6. **Answer** — send retrieved code + question to `Claude -> GPT -> Gemini -> Ollama` and return the first success.

## Run

CLI (edit `REPO_URL` and `QUERY` in `src/main.py`):

```bash
uv run python -m src.main
```

API:

```bash
uv run uvicorn src.api:app --port 8000
```

```bash
curl -X POST http://localhost:8000/repos \
  -H 'Content-Type: application/json' \
  -d '{"repo_url":"https://github.com/user/repo.git"}'

curl 'http://localhost:8000/repos/query?repo_url=https://github.com/user/repo.git&query=How%20does%20auth%20work%3F'
```

`POST /repos` indexes a repo; `GET /repos/query` only reads the existing index. API docs: `/docs`.

## Docker

```bash
docker build -t codebase-rag .
docker run --rm -p 8000:8000 \
  -e QDRANT_URL=https://your-cluster.qdrant.tech \
  -e QDRANT_API_KEY=your_qdrant_key \
  -e GOOGLE_API_KEY=your_gemini_key \
  -v codebase-rag-models:/app/data/model_cache \
  codebase-rag
```

The container serves the API on port 8000.

## Tests

```bash
uv run pytest tests/ -v
```
