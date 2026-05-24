import asyncio
import time

from src.evaluation.judge import evaluate_rag_turn
from src.generation.llm import generate_rag_response
from src.ingestion.indexer import retrieve_hybrid
from src.ingestion.rerank import CrossEncoderReranker
from src.utils.postprocess import consolidate_results

TEST_SUITE = [
    {"repo": "my-backend", "query": "Where is the JWT token validated?"},
    {"repo": "my-backend", "query": "How does the webhook processor handle retries?"},
    {"repo": "my-backend", "query": "Explain the database connection pooling setup."},
]


async def run_regression_suite():
    print("🚀 Starting RAG Automated Evaluation Suite...")
    reranker = CrossEncoderReranker()

    total_context_score = 0
    total_faithfulness = 0
    total_relevance = 0

    for idx, test in enumerate(TEST_SUITE):
        print(f"\n🧪 Running Test {idx + 1}/{len(TEST_SUITE)}: '{test['query']}'")

        # 1. Execute Retrieval (Assuming retrieve_hybrid is still sync)
        raw_docs = retrieve_hybrid(
            query=test["query"], repo_name=test["repo"], limit=40
        )
        consolidated = consolidate_results(raw_docs, score_threshold=0.10)
        final_context = reranker.rerank(
            query=test["query"], retrieved_docs=consolidated, top_k=5
        )

        # 2. Execute Generation (Now awaited)
        answer = await generate_rag_response(
            query=test["query"], retrieved_payloads=final_context
        )

        # 3. Execute LLM Judge Evaluation (Now awaited)
        score = await evaluate_rag_turn(test["query"], final_context, answer)

        print(f"   ↳ Context Relevance: {score.context_relevance}/5")
        print(f"   ↳ Faithfulness:      {score.faithfulness}/5")
        print(f"   ↳ Answer Relevance:  {score.answer_relevance}/5")
        print(f"   ↳ Judge Reasoning:   {score.reasoning}")

        total_context_score += score.context_relevance
        total_faithfulness += score.faithfulness
        total_relevance += score.answer_relevance

        time.sleep(1)

    count = len(TEST_SUITE)
    print("\n=========================================")
    print("📊 FINAL RAG PIPELINE BENCHMARKS:")
    print(f"Average Context Precision: {total_context_score / count:.2f} / 5.0")
    print(f"Average System Grounding:  {total_faithfulness / count:.2f} / 5.0")
    print(f"Average Answer Relevance:  {total_relevance / count:.2f} / 5.0")
    print("=========================================")


if __name__ == "__main__":
    # Boot the asyncio event loop to run the suite
    asyncio.run(run_regression_suite())
