from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import InstructorBaseRagasLLM
from ragas.metrics.collections import (
    AnswerCorrectness,
    AnswerRelevancy,
    Faithfulness,
)


async def calculate_faithfulness(
    question: str,
    answer: str,
    retrieved_contexts: list[str],
    evaluator_llm: InstructorBaseRagasLLM,
) -> float:
    if not question.strip():
        raise ValueError("The question is empty")

    if not answer.strip():
        raise ValueError("The answer is empty")

    if not retrieved_contexts:
        return 0.0

    scorer = Faithfulness(llm=evaluator_llm)

    result = await scorer.ascore(
        user_input=question,
        response=answer,
        retrieved_contexts=retrieved_contexts,
    )

    score = float(result.value)

    if not 0.0 <= score <= 1.0:
        raise ValueError(f"Invalid Faithfulness score: {score}")

    return score


async def calculate_answer_correctness(
    question: str,
    answer: str,
    reference_answer: str,
    evaluator_llm: InstructorBaseRagasLLM,
    evaluator_embeddings: OpenAIEmbeddings,
) -> float:
    if not question.strip():
        raise ValueError("The question is empty")

    if not answer.strip():
        raise ValueError("The answer is empty")

    if not reference_answer.strip():
        raise ValueError("The reference answer is empty")

    scorer = AnswerCorrectness(
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        weights=[0.75, 0.25],
    )

    result = await scorer.ascore(
        user_input=question,
        response=answer,
        reference=reference_answer,
    )

    score = float(result.value)

    if not -0.25 <= score <= 1.0:
        raise ValueError(f"Invalid Answer Correctness score: {score}")

    return score


async def calculate_answer_relevancy(
    question: str,
    answer: str,
    evaluator_llm: InstructorBaseRagasLLM,
    evaluator_embeddings: OpenAIEmbeddings,
) -> float:
    if not question.strip():
        raise ValueError("The question is empty")

    if not answer.strip():
        raise ValueError("The answer is empty")

    scorer = AnswerRelevancy(
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        strictness=3,
    )

    result = await scorer.ascore(
        user_input=question,
        response=answer,
    )

    score = float(result.value)

    if not -1.0 <= score <= 1.0:
        raise ValueError(f"Invalid Answer Relevancy score: {score}")

    return score


def calculate_abstention_accuracy(
    reference_answer: str | None,
    abstained: bool,
) -> float:
    expected_abstention = reference_answer is None

    return 1.0 if abstained == expected_abstention else 0.0
