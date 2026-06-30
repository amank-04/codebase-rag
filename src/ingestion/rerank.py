import math
import time

from fastembed.rerank.cross_encoder import TextCrossEncoder

from src.core.config import settings
from src.core.logger import get_logger

logger = get_logger(__name__)


def sigmoid(x: float) -> float:
    """Squashes raw model logits into a clean 0.0 to 1.0 probability score."""
    try:
        return 1 / (1 + math.exp(-x))
    except OverflowError:
        # Fallback for massive negative number
        return 0.0 if x < 0 else 1.0


class CrossEncoderReranker:
    _instance = None
    model: TextCrossEncoder

    def __new__(cls):
        """Singleton pattern to ensure the model is only loaded into memory once."""
        if cls._instance is None:
            cls._instance = super(CrossEncoderReranker, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        if not hasattr(self, "model"):
            model_name = "BAAI/bge-reranker-base"
            logger.info("loading_reranker_model", model=model_name)
            from src.core.config import settings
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
        """
        Scores the query against retrieved documents, drops chunks below the
        confidence threshold, and returns up to top_k results.
        """
        if not retrieved_docs:
            return []

        start_time = time.perf_counter()

        passages = [doc["code"] for doc in retrieved_docs]

        # Run the Cross-Encoder
        raw_scores = list(self.model.rerank(query, passages))

        # Convert logits to probabilities and zip with the original docs
        scored_docs = []
        for raw_score, doc in zip(raw_scores, retrieved_docs):
            confidence = sigmoid(raw_score)
            scored_docs.append((confidence, doc))

        # Sort by the confidence score (highest first)
        scored_docs.sort(key=lambda x: x[0], reverse=True)

        # Filter by threshold and top_k limit
        final_docs = []
        for confidence, doc in scored_docs:
            # Stop when maximum allowed chunks reached
            if len(final_docs) >= top_k:
                break

            # Keep chunks that pass the confidence threshold
            if confidence >= confidence_threshold:
                doc["metadata"]["rerank_confidence"] = round(confidence, 4)
                final_docs.append(doc)

        duration = time.perf_counter() - start_time

        # Log chunks rejected by the threshold
        logger.info(
            "rerank_completed",
            input_docs=len(retrieved_docs),
            output_docs=len(final_docs),
            dropped_by_threshold=(len(retrieved_docs) - len(final_docs)),
            duration_s=round(duration, 4),
        )

        return final_docs
