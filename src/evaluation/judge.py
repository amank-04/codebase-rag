from pydantic import BaseModel, Field

from src.core.logger import get_logger
from src.generation.llm import call_cloud_llm  # Your existing LLM caller

logger = get_logger(__name__)


class RAGEvaluationScore(BaseModel):
    context_relevance: int = Field(
        ..., ge=1, le=5, description="1-5 score on retrieved context quality"
    )
    faithfulness: int = Field(
        ..., ge=1, le=5, description="1-5 score on avoiding hallucinations"
    )
    answer_relevance: int = Field(
        ..., ge=1, le=5, description="1-5 score on answering the user query"
    )
    reasoning: str = Field(..., description="Brief explanation for the given scores")


JUDGE_PROMPT_TEMPLATE = """
You are an expert Codebase RAG Evaluator. Analyze the interaction below and score it strictly from 1 to 5 based on the provided metrics.

USER QUERY:
{query}

RETRIEVED CODE CONTEXT:
{context}

GENERATED ANSWER:
{answer}

EVALUATION METRICS:
1. Context Relevance (1-5): Does the retrieved code contain the exact functions/classes needed to answer the query? (5 = Perfect match, 1 = Irrelevant)
2. Faithfulness (1-5): Is the generated answer entirely grounded in the retrieved code? Did the system hallucinate external library assumptions? (5 = Perfectly grounded, 1 = Total hallucination)
3. Answer Relevance (1-5): Does the answer directly solve the developer's query without unnecessary rambling? (5 = Direct and accurate, 1 = Misses the point)

Respond ONLY with a valid JSON object matching this schema:
{{
  "context_relevance": int,
  "faithfulness": int,
  "answer_relevance": int,
  "reasoning": "string"
}}
"""


async def evaluate_rag_turn(
    query: str, retrieved_docs: list[dict], generated_answer: str
) -> RAGEvaluationScore:
    """Passes the RAG execution trace to a cloud LLM to mathematically score the quality."""

    context_str = "\n\n".join(
        [f"--- {d['file_path']} ---\n{d['code']}" for d in retrieved_docs]
    )
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        query=query, context=context_str, answer=generated_answer
    )

    try:
        # Await the new async caller
        raw_response = await call_cloud_llm(prompt, response_format="json_object")
        score = RAGEvaluationScore.model_validate_json(raw_response)

        logger.info(
            "rag_evaluation_completed",
            context_score=score.context_relevance,
            faithfulness_score=score.faithfulness,
            relevance_score=score.answer_relevance,
        )
        return score
    except Exception as e:
        logger.error("rag_evaluation_failed", error=str(e))
        return RAGEvaluationScore(
            context_relevance=0,
            faithfulness=0,
            answer_relevance=0,
            reasoning="Evaluation Failed",
        )
