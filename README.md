# Codebase RAG — Developer Knowledge Assistant

> **Stop grepping, start querying.** A local-first, low-latency, and high-precision RAG engine built to help developers safely onboard, navigate unfamiliar codebases, and pinpoint the root cause of pipeline issues without reading massive files.

---

## 🚀 Key Architectural Strengths

* **AST-Native Parsing:** Uses **Tree-sitter** to parse language grammar into Abstract Syntax Trees, slicing code accurately at function/class boundaries rather than relying on arbitrary character splitting.
* **Cost-Efficient Hybrid Search:** Blends semantic intent (**Nomic Dense Vectors**) and exact keyword matching (**BM42 Sparse Vectors**) directly inside **Qdrant**, ranked using Reciprocal Rank Fusion (RRF).
* **Zero-Hallucination Guardrails:** Implements a strict, context-grounded prompt window with deterministic fallback rules. If the answer isn't in the codebase context, the LLM will explicitly decline to answer rather than inventing logic.
* **Hybrid Intelligence Engine:** Features an intelligent provider chain that automatically shifts from a local instance to lightning-fast, ultra-low-cost cloud models depending on environment configurations.

---

## 🛠️ The Fallback Chain & Cost Optimization

To support developers on any hardware constraint, the system follows a hierarchical model tier routing. It uses the most cost-efficient, code-focused model available based on your `.env` keys:

$$\text{Claude 3.5 Haiku} \rightarrow \text{Gemini 1.5 Flash} \rightarrow \text{GPT-4o Mini} \rightarrow \text{Ollama (Local Fallback: Qwen2.5-Coder:3b)}$$

> 💡 **Low-Spec Hardware Note:** If you are running on a low-spec machine or lacking a dedicated GPU, running fully local inference on your CPU can cause major execution latency. We highly recommend adding a **Gemini** or **Claude** API key to your `.env` to offload inference to the cloud for a fraction of a cent per query while keeping your vector storage native and secure.

---

## 🧰 Tech Stack

* **Package Manager:** `uv` (Ultra-fast Python project management)
* **Parsing Engine:** Tree-sitter (Python, TypeScript, JavaScript, HTML, Markdown)
* **Embeddings & Vector Database:** FastEmbed (CPU-optimized ONNX runtime) & Qdrant DB
* **User Interface:** Streamlit (Streaming terminal context to a clean Web UI)
* **Orchestration:** Docker Compose (Multi-stage builds, persistent volumes, automated init-containers)

---

## 🗂️ AST Parser Language Support

The pipeline features a modular routing architecture designed to handle distinct structural chunking strategies based on file types. While fallback mechanisms ingest any plaintext file, deep AST-level chunking is systematically enabled for the following languages:

| Language | Supported Extensions | Parsing Strategy / Core | Status |
| :--- | :--- | :--- | :--- |
| **TypeScript** | `.ts`, `.tsx` | Tree-sitter AST (`TypeScriptParser`) | ✅ Production Ready |
| **JavaScript** | `.js`, `.jsx` | Tree-sitter AST (`TypeScriptParser`) | ✅ Production Ready |
| **HTML** | `.html` | DOM Component Extraction (`BeautifulSoup4`) | ✅ Production Ready |
| **Markdown** | `.md` | Documentation Structural Chunking | ✅ Production Ready |
| **Python** | `.py` | Bare Fallback (Raw Context Chunking) | 🧪 Planned AST Integration |

### 🛠️ How to Add a New Language Parser
The system is built to be easily extensible. To introduce an AST parser for a new language (e.g., Python, Go, Rust):

1. **Register the Extension:** Add the file extension mapping to the `self.EXTENSION_MAP` dictionary inside `src/parsers/parser.py`.
2. **Implement the Base Class:** Create your parser under `src/parsers/[language]/parser.py`, inheriting from `BaseLangParser` (found in `src/parsers/base.py`).
3. **Define Tree-sitter Queries:** Author your structural S-expression queries (capturing definitions, names, blocks) in a `queries.py` file within your new parser directory.
4. **Route the Parser:** Instantiate and link your new language parser inside the `GlobalParser.parse_file` routing layer.

---

## ⚡ Quick Start (Zero-Touch Local Deployment)

The entire stack is containerized. A dedicated `ollama-init` service acts as an automated setup step—waiting for the model server to become healthy, verifying or pulling the LLM file, and then yielding directly to your application container.

### 1. Configure the Environment

Clone the repository and copy the example environment file:

```bash
cp .env.example .env

```

*(Optional: Open `.env` and paste your cloud provider API keys to skip local CPU model inference).*

### 2. Boot the Engine

Run the Docker Compose orchestration to launch the Streamlit frontend, Qdrant database, and Ollama server:

```bash
docker compose up --build

```

### 3. Open the UI

Navigate to **`http://localhost:8501`** in your browser.

* Paste any public Git URL into the sidebar to pull, parse, and embed the repository into Qdrant.
* Ask direct questions about the codebase structure (e.g., *"Where are the Redux actions defined?"*, *"How does user authorization validate the JWT?"*).

---

## 📦 Directory Layout

```text
├── src/
│   ├── core/          # App configuration, Pydantic settings, and logging
│   ├── generation/    # LLM token routing logic, prompt templates, and streaming clients
│   ├── ingestion/     # Git repo loaders, vector indexers, and FastEmbed logic
│   ├── parsers/       # Language-specific Tree-sitter AST extraction strategies
│   ├── utils/         # Post-processing and context consolidation algorithms
│   └── ui.py          # Streamlit UI implementation
├── Dockerfile         # Multi-stage, lean runtime image configuration
├── docker-compose.yml # Orchestration stack containing app, database, and init services
└── pyproject.toml     # Pinpointed Python dependency definitions

```

---

## 🤝 Contributing for Pipeline Maintenance

Want to help optimize the pipeline? We prioritize efficiency. Keep these design goals in mind:

* Ensure all database calls utilize batch operations (e.g. unified scroll queries during sibling hydration loops) to avoid $N+1$ query issues across the network.
* Keep dependencies lightweight; avoid pulling heavy framework libraries (`torch`, `transformers`) into the ingest layer—rely on FastEmbed's lean ONNX footprint.
