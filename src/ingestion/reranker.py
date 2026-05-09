from FlagEmbedding import FlagReranker

from src.core.logger import get_logger

logger = get_logger(__name__)

reranker = FlagReranker(
    "BAAI/bge-reranker-base", use_fp16=True, batch_size=16, max_length=512
)


def get_scores(query: str, docs: list[str]):
    if not docs:
        return []

    pairs = [(query, doc) for doc in docs]

    try:
        scores = reranker.compute_score(pairs)
        return scores
    except Exception as e:
        logger.error(f"Reranker failed: {e}")
        return []
