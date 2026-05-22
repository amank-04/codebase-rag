import time

from fastembed.rerank.cross_encoder import TextCrossEncoder

from src.core.logger import get_logger

logger = get_logger(__name__)


class CrossEncoderReranker:
    _instance = None

    def __new__(cls):
        """Singleton pattern to ensure the model is only loaded into memory once."""
        if cls._instance is None:
            cls._instance = super(CrossEncoderReranker, cls).__new__(cls)
            model_name = "BAAI/bge-reranker-base"
            logger.info("loading_reranker_model", model=model_name)
            cls._instance.model = TextCrossEncoder(model_name=model_name)
        return cls._instance

    def rerank(
        self, query: str, retrieved_docs: list[dict], top_k: int = 5
    ) -> list[dict]:
        """Scores the user query against the retrieved documents and sorts by relevance."""
        if not retrieved_docs:
            return []

        start_time = time.perf_counter()

        # Extract the raw text code blocks for cross-encoder
        passages = [doc["code"] for doc in retrieved_docs]

        # Cross-Encoder
        scores = list(self.model.rerank(query, passages))

        # Zip the scores with the original document payloads
        scored_docs = list(zip(scores, retrieved_docs))

        # Sort in descending order by the cross-encoder score
        scored_docs.sort(key=lambda x: x[0], reverse=True)

        # Filter out the noise and return just the top_k
        final_docs = []
        for score, doc in scored_docs[:top_k]:
            # Inject the rerank score into the metadata for debugging
            doc["metadata"]["rerank_score"] = round(float(score), 4)
            final_docs.append(doc)

        duration = time.perf_counter() - start_time
        logger.info(
            "rerank_completed",
            input_docs=len(retrieved_docs),
            output_docs=len(final_docs),
            duration_s=round(duration, 4),
        )

        return final_docs
