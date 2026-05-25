from src.core.logger import get_logger
from src.main import add_new_repo
from src.workers.celery import celery_app

logger = get_logger(__name__)


@celery_app.task(bind=True, name="ingest_repository_task")
def ingest_repository_task(self, target_url: str):
    """
    Executes the ingestion pipeline on an isolated worker node.
    """
    logger.info("celery_task_started", task_id=self.request.id, target=target_url)

    try:
        # Update state to let the frontend know we are actively working
        self.update_state(state="PROCESSING", meta={"progress": "Cloning & Parsing..."})

        # Run CPU-bound pipeline
        add_new_repo(target_url)

        return {"status": "success", "target": target_url}

    except Exception as e:
        logger.error(
            "celery_task_failed", task_id=self.request.id, error=str(e), exc_info=True
        )
        # Automatically mark this as FAILED in Redis
        raise e
