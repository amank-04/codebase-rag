from fastembed.rerank.cross_encoder import TextCrossEncoder

encoder = TextCrossEncoder(model_name="BAAI/bge-reranker-base")


def rerank_results(query: str, docs: list):
    scores = list(encoder.rerank(query, docs))

    return scores
