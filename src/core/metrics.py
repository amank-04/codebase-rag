from prometheus_client import Counter, Gauge, Histogram

# --- HTTP API Metrics ---
HTTP_REQUEST_DURATION = Histogram(
    "http_request_duration_seconds",
    "Latency of HTTP requests in seconds",
    ["method", "endpoint", "status_code"],
)

# --- Ingestion Pipeline Metrics ---
INGESTION_DURATION = Histogram(
    "repo_ingestion_duration_seconds",
    "Time taken to clone, parse, and index a repository",
    ["repo_name", "status"],
)

ACTIVE_INGESTION_TASKS = Gauge(
    "active_ingestion_tasks", "Number of background ingestion tasks currently running"
)

TOTAL_FILES_PARSED = Counter(
    "total_files_parsed_count",
    "Total number of files successfully parsed",
    ["language"],
)

# --- LLM & RAG Metrics ---
LLM_TIME_TO_FIRST_TOKEN = Histogram(
    "llm_time_to_first_token_seconds",
    "Time taken before the LLM yields the first chunk (TTFT)",
    ["provider", "model"],
)

QDRANT_SEARCH_LATENCY = Histogram(
    "qdrant_search_latency_seconds",
    "Time taken for Qdrant to return hybrid search results",
)

PIPELINE_ERRORS = Counter(
    "pipeline_errors_total",
    "Total number of caught exceptions across the pipeline",
    ["module", "error_type"],
)
