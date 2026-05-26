# 🚀 Enterprise Codebase RAG

A high-performance, local-first AIOps pipeline for chatting with your codebase.

Unlike standard document RAGs, this engine uses **Tree-sitter AST parsing** to understand code structure (Classes, Functions, Endpoints) and features a stateful **Diff Engine** to guarantee lightning-fast updates. It is fully asynchronous, observable, and built for production.

## ✨ Core Features

* 🌳 **AST-Aware Chunking:** Intelligently parses Python, Java (Spring Boot), and JS/TS into logical code blocks.
* 🎯 **Two-Stage Retrieval:** Lightning-fast Bi-Encoder (Qdrant) ➔ High-precision Cross-Encoder (BAAI BGE-Reranker).
* 🔄 **Stateful Diff Engine:** SHA-256 hashing ensures only modified or new files are parsed/embedded on re-ingestion.
* 🌊 **Async Streaming:** Server-Sent Events (SSE) for zero-blocking, ChatGPT-style token delivery.
* 👷 **Distributed Queues:** Heavy AST parsing is offloaded to a Celery + Redis worker pool, keeping the FastAPI thread instantly responsive.
* 📊 **Deep Observability:** Built-in Prometheus metrics (`/metrics`) and structured JSON logging (`structlog`).
* 🧪 **Automated RAG Evaluation:** LLM-as-a-Judge suite to mathematically measure Context Precision and Faithfulness on every PR.

---

## 🏗️ Architecture

The system runs entirely via Docker Compose across 5 decoupled services:

1. **API Server:** FastAPI (Async API, Metrics, Streaming).
2. **Message Broker:** Redis (Task routing).
3. **Worker Node:** Celery (AST Parsing, Diff Calculation, Embedding).
4. **Vector Database:** Qdrant (Hybrid Search & Payload Indexing).
5. **Local LLM:** Ollama (Fallback Generation).

---

## ⚙️ Installation & Setup

### 1. Prerequisites

* [Docker & Docker Compose](https://docs.docker.com/compose/install/)
* [uv](https://github.com/astral-sh/uv) (for local development/testing)

### 2. Environment Variables

Create a `.env` file in the root directory:

```env
# Vector DB & Broker
QDRANT_URL=http://qdrant:6333
REDIS_URL=redis://redis:6379/0

# Cloud LLM Providers (Optional - Engine defaults to local Ollama if empty)
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-...
GOOGLE_API_KEY=AIza...

# Local Fallback
OLLAMA_HOST=http://ollama:11434
OLLAMA_MODEL=qwen2.5-coder:3b

```

### 3. Spin Up the Cluster

```bash
docker compose up --build -d

```

*Note: On the first boot, the `ollama-init` container will automatically download the LLM weights. This may take a few minutes depending on your connection.*

---

## 💻 API Usage

Once running, the interactive Swagger documentation is available at: `http://localhost:8000/docs`.

### 1. Ingest a Repository (Async Job)

Submit a Git URL or mapped local directory. The API responds instantly with a task ID.

```bash
curl -X POST "http://localhost:8000/api/v1/repos" \
     -H "Content-Type: application/json" \
     -d '{"target": "https://github.com/your-org/your-repo"}'

# Returns: {"name": "repos/your-org/your-repo", "status": "indexing_queued", "task_id": "1234-abcd"}

```

### 2. Check Ingestion Status

```bash
curl "http://localhost:8000/api/v1/repos/task/1234-abcd"

# Returns: {"task_id": "1234-abcd", "state": "PROCESSING", "meta": {"progress": "Cloning & Parsing..."}}

```

### 3. Chat with the Codebase (SSE Stream)

```bash
curl -X POST "http://localhost:8000/api/v1/chat" \
     -H "Content-Type: application/json" \
     -d '{
           "repo_name": "repos/your-org/your-repo", 
           "query": "Where is the JWT token validated?"
         }'

```

---

## 📂 Project Structure

```text
.
├── docker-compose.yml       # Multi-container orchestration
├── Dockerfile               # Unified image for API and Celery Worker
├── pyproject.toml           # uv dependencies
├── src/
│   ├── api/                 # FastAPI routes, Pydantic models, server config
│   ├── core/                # JSON structured logger, Prometheus metrics registry
│   ├── evaluation/          # LLM-as-a-judge scoring logic
│   ├── generation/          # Async LLM streaming (Claude/OpenAI/Ollama)
│   ├── ingestion/           # Git loader, SHA-256 Diff Engine, Qdrant indexer
│   ├── parsers/             # Tree-sitter AST parsers (Java, Python, JS/TS)
│   ├── retrieval/           # Hybrid search + FastEmbed Cross-Encoder reranker
│   └── workers/             # Celery app initialization and background tasks
└── tests/
    └── run_evals.py         # Automated regression test suite for the RAG Triad

```

---

## 🛠️ Development & Evaluation

We use `uv` for lightning-fast dependency management.

**Install local dependencies:**

```bash
uv sync

```

**Run the Automated Evaluation Suite:**
Whenever you tweak chunk sizes, re-ranker thresholds, or AST parsing logic, run the test suite to mathematically prove your changes improved system accuracy:

```bash
python tests/run_evals.py

```

**View Metrics:**
Prometheus metrics (TTFT, latency, indexing throughput) are exposed at:
`http://localhost:8000/metrics`
