import hashlib
import hmac

from fastapi import APIRouter, Header, HTTPException, Request

from src.core.config import settings
from src.core.logger import get_logger
from src.workers.tasks import ingest_repository_task

logger = get_logger(__name__)
router = APIRouter()


@router.post("/v1/webhooks/github")
async def github_push_webhook(
    request: Request,
    x_hub_signature_256: str = Header(None, description="GitHub's HMAC signature"),
):
    """
    Listens for GitHub push events. Verifies the cryptographic signature,
    and automatically triggers a background indexing job on the default branch.
    """
    # Ensure the secret is configured
    if not settings.github_webhook_secret:
        logger.error("webhook_secret_missing")
        raise HTTPException(
            status_code=500, detail="Server not configured for webhooks."
        )

    # Cryptographic Signature Verification
    if not x_hub_signature_256:
        raise HTTPException(status_code=401, detail="Missing signature header.")

    payload = await request.body()
    expected_signature = (
        "sha256="
        + hmac.new(
            settings.github_webhook_secret.encode("utf-8"),
            msg=payload,
            digestmod=hashlib.sha256,
        ).hexdigest()
    )

    # Use compare_digest to prevent timing attacks
    if not hmac.compare_digest(expected_signature, x_hub_signature_256):
        logger.warning(
            "invalid_github_webhook_signature",
            ip=request.client.host if request.client else "",
        )
        raise HTTPException(status_code=401, detail="Invalid webhook signature.")

    # Parse the GitHub Event Type
    event = request.headers.get("x-github-event")
    if event == "ping":
        return {"status": "pong", "message": "Webhook successfully connected!"}

    if event != "push":
        return {"status": "ignored", "reason": f"Event '{event}' is not handled."}

    # Filter for Default Branch Pushes
    data = await request.json()
    ref = data.get("ref", "")
    default_branch = data.get("repository", {}).get("default_branch", "main")

    if ref != f"refs/heads/{default_branch}":
        return {
            "status": "ignored",
            "reason": f"Push to non-default branch ({ref}) ignored.",
        }

    # Extract Repository Target and Dispatch Celery Job
    repo_url = data.get("repository", {}).get("clone_url")
    if not repo_url:
        raise HTTPException(
            status_code=400, detail="Payload missing repository clone URL."
        )

    logger.info("github_push_detected", repo=repo_url, branch=default_branch)

    # Send to the Redis message broker
    task = ingest_repository_task.delay(repo_url)

    return {
        "status": "accepted",
        "repo": repo_url,
        "task_id": task.id,
        "message": "Update queued in background workers.",
    }
