import time
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import make_asgi_app

from src.api.routes import router
from src.api.webhooks import router as webhook_router
from src.core.logger import get_logger, setup_logging
from src.core.metrics import HTTP_REQUEST_DURATION

setup_logging()
logger = get_logger("api_server")

app = FastAPI(title="Codebase RAG API")

# Prometheus Metrics Endpoint
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    """Tracks latency, injects trace IDs, and records Prometheus metrics."""
    request_id = str(uuid4())

    # Bind request_id to the logger context for this specific request
    bound_logger = logger.bind(
        request_id=request_id, path=request.url.path, method=request.method
    )

    start_time = time.perf_counter()

    try:
        response = await call_next(request)
        process_time = time.perf_counter() - start_time

        # Record Metric
        HTTP_REQUEST_DURATION.labels(
            method=request.method,
            endpoint=request.url.path,
            status_code=response.status_code,
        ).observe(process_time)

        # Log successful JSON trace
        bound_logger.info(
            "request_completed",
            status=response.status_code,
            duration_s=round(process_time, 4),
        )

        response.headers["X-Request-ID"] = request_id
        return response

    except Exception as e:
        process_time = time.perf_counter() - start_time
        bound_logger.error(
            "request_failed",
            error=str(e),
            duration_s=round(process_time, 4),
            exc_info=True,
        )
        raise


app.include_router(router, prefix="/api")
app.include_router(webhook_router, prefix="/api")


@app.get("/healthz")
async def health_check():
    return {"status": "ok", "engine": "online"}
