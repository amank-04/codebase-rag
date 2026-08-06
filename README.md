# Codebase RAG

Local-first RAG engine for chatting with any codebase. Uses **Tree-sitter AST parsing** for structure-aware chunking and **Qdrant hybrid search** (dense + sparse vectors) for retrieval.

No Docker, no Redis, no Celery. Single Python process. Embedded vector database.

## Features

- **AST-Aware Chunking** — Tree-sitter parses Python, Java, TypeScript/JavaScript into functions, classes, methods (not arbitrary text splits)
- **Hybrid Search** — Nomic dense embeddings + BM42 sparse vectors with RRF fusion
- **Diff Engine** — SHA-256 file hashing. Only new/modified files get re-parsed and re-embedded on subsequent runs
- **Multi-Provider LLM** — Priority chain: Claude → Gemini → OpenAI → Ollama (local fallback)
- **Streaming** — Async token streaming via FastAPI SSE
- **Cross-Encoder Reranker** — Optional BAAI/bge-reranker-base for precision filtering

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Parsing | Tree-sitter (Python, TypeScript, Java grammars) |
| Dense Embeddings | Nomic `nomic-embed-text-v1.5` via FastEmbed (CPU) |
| Sparse Embeddings | Qdrant `bm42-all-minilm-l6-v2-attentions` via FastEmbed |
| Vector DB | Qdrant Embedded (local storage, no Docker) |
| API | FastAPI + Uvicorn |
| LLM | Anthropic / Google / OpenAI / Ollama |
| Git | GitPython |

## Project Structure

```
src/
├── api/
│   ├── models.py          # Request models
│   ├── routes.py           # REST endpoints
│   └── server.py           # FastAPI app
├── core/
│   ├── config.py           # Pydantic settings (.env)
│   └── logger.py           # Logging setup
├── generation/
│   ├── llm.py              # Multi-provider LLM streaming
│   └── prompt.py           # System prompt template
├── ingestion/
│   ├── diff_engine.py      # SHA-256 delta detection
│   ├── embedder.py         # Dense + sparse encoding
│   ├── indexer.py          # Qdrant upsert + hybrid search
│   ├── loader.py           # Git clone / local file reading
│   └── rerank.py           # Cross-encoder reranker
├── parsers/
│   ├── base.py             # Abstract parser + Tree-sitter base
│   ├── models.py           # ParsedChunk dataclass
│   ├── parser.py           # GlobalParser (routes by extension)
│   ├── python/             # Python grammar + queries
│   ├── typescript/         # TS/JS grammar + queries
│   └── java/               # Java grammar + queries
├── utils/
│   ├── loader_helper.py    # Excluded dirs/files/extensions
│   └── postprocess.py      # Score filtering + per-file merging
└── main.py                 # CLI pipeline entry point
```

## Setup

### Prerequisites

- Python 3.12
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- Ollama running locally (if no cloud API keys)

### Install

```bash
git clone <repo-url>
cd codebase-rag

# With uv
uv sync

# Or with pip
pip install -e .
```

### Configure

Copy and edit the env file:

```bash
cp .env.example .env
```

```env
# Qdrant stores data here (no Docker needed)
QDRANT_PATH=./data/qdrant_db

# Cloud LLM (optional, falls back to Ollama if all empty)
ANTHROPIC_API_KEY=
GOOGLE_API_KEY=
OPENAI_API_KEY=

# Local LLM fallback
OLLAMA_MODEL=qwen2.5-coder:3b
```

## Usage

### CLI Pipeline

Edit the constants at the top of `src/main.py`:

```python
REPO_URL = "https://github.com/fastapi/fastapi.git"
QUERY = "How does FastAPI handle dependency injection?"
```

Run:

```bash
python -m src.main
```

This does two steps:
1. **Ingest** — clones repo, AST-parses files, embeds, indexes to Qdrant
2. **Query** — hybrid search + LLM streaming response to terminal

### API Server

```bash
uvicorn src.api.server:app --port 8000
```

Swagger docs at `http://localhost:8000/docs`

### API Endpoints

#### Ingest a repository

```bash
curl -X POST http://localhost:8000/api/v1/repos \
  -H "Content-Type: application/json" \
  -d '{"target": "https://github.com/user/repo.git"}'
```

Returns `202` with status. Ingestion runs in background.

#### Check ingestion status

```bash
curl http://localhost:8000/api/v1/repos/status/repos/user/repo
```

#### List indexed repos

```bash
curl http://localhost:8000/api/v1/repos
```

#### Search code

```bash
curl -X POST http://localhost:8000/api/v1/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query": "authentication middleware", "repo_name": "repos/user/repo"}'
```

#### Chat (streaming)

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "repo_name": "repos/user/repo",
    "messages": [{"role": "user", "content": "How does auth work?"}]
  }'
```

## How It Works

```
Git URL / Local Path
        │
        ▼
   repo_loader()          ← Clone or read files, SHA-256 hash each
        │
        ▼
  IngestionDiffEngine     ← Compare hashes against Qdrant, find new/modified/deleted
        │
        ▼
   GlobalParser           ← Tree-sitter AST → functions, classes, methods
        │
        ▼
  encode_dual_vectors()   ← Nomic dense + BM42 sparse embeddings
        │
        ▼
  add_points_to_db()      ← Upsert hybrid vectors to Qdrant (embedded)
        │
        ▼
  retrieve_hybrid()       ← RRF fusion search (dense + sparse prefetch)
        │
        ▼
  consolidate_results()   ← Score filter + per-file merge + line-order sort
        │
        ▼
  stream_rag_response()   ← Claude / Gemini / OpenAI / Ollama streaming
```

## Local Path Ingestion

Index a local project without cloning:

```bash
# In main.py
REPO_URL = "/home/user/projects/my-app"
```

Or via API:

```bash
curl -X POST http://localhost:8000/api/v1/repos \
  -d '{"target": "/absolute/path/to/project"}'
```

## License

MIT
