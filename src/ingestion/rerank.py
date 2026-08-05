import logging
import math
import time

from fastembed.rerank.cross_encoder import TextCrossEncoder

from src.core.config import settings

logger = logging.getLogger(__name__)


def sigmoid(x: float) -> float:
    """Squashes raw logits into a 0.0-1.0 probability score."""
    try:
        return 1 / (1 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


class CrossEncoderReranker:
    _instance = None
    model: TextCrossEncoder

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not hasattr(self, "model"):
            model_name = "BAAI/bge-reranker-base"
            logger.info(f"Loading reranker model: {model_name}")
            self.model = TextCrossEncoder(
                model_name=model_name, cache_dir=settings.fastembed_cache_path
            )

    def rerank(
        self,
        query: str,
        retrieved_docs: list[dict],
        top_k: int = 5,
        confidence_threshold: float = 0.30,
    ) -> list[dict]:
        """Scores query against docs, filters by confidence, returns top_k."""
        if not retrieved_docs:
            return []

        start_time = time.perf_counter()
        passages = [doc["code"] for doc in retrieved_docs]
        raw_scores = list(self.model.rerank(query, passages))

        scored_docs = sorted(
            [(sigmoid(score), doc) for score, doc in zip(raw_scores, retrieved_docs)],
            key=lambda x: x[0],
            reverse=True,
        )

        final_docs = []
        for confidence, doc in scored_docs:
            if len(final_docs) >= top_k:
                break
            if confidence >= confidence_threshold:
                doc["metadata"]["rerank_confidence"] = round(confidence, 4)
                final_docs.append(doc)

        duration = time.perf_counter() - start_time
        logger.info(
            f"Rerank completed: {len(retrieved_docs)} input, "
            f"{len(final_docs)} output, {round(duration, 4)}s"
        )

        return final_docs
