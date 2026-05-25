import os

from celery import Celery

# Default to localhost if running locally, or the docker service name 'redis'
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery(
    "codebase_rag", broker=REDIS_URL, backend=REDIS_URL, include=["src.workers.tasks"]
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    # Prevent one massive repo from starving the queue
    worker_prefetch_multiplier=1,
)
