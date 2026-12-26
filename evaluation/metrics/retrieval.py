from ragas.dataset_schema import SingleTurnSample
from ragas.llms import InstructorBaseRagasLLM
from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall
from ragas.metrics.collections import ContextPrecision, ContextRecall

from evaluation.models import ReferenceEvidence
from evidence_lens.models import SearchResult


def get_reference_page_ids(
    reference_evidence: list[ReferenceEvidence],
) -> set[str]:
    return {
        f"{evidence.source}:{page_number}"
        for evidence in reference_evidence
        for page_number in evidence.page_numbers
    }


def get_retrieved_page_ids(
    search_results: list[SearchResult],
) -> set[str]:
    return {
        f"{search_result.chunk.source}:{page_number}"
        for search_result in search_results
        for page_number in search_result.chunk.page_numbers
    }


async def calculate_page_precision(
    retrieved_page_ids: set[str],
    reference_page_ids: set[str],
) -> float:
    if not reference_page_ids:
        raise ValueError("Empty reference identifiers")

    if not retrieved_page_ids:
        return 0.0

    sample = SingleTurnSample(
        retrieved_context_ids=list(retrieved_page_ids),
        reference_context_ids=list(reference_page_ids),
    )
    score = await IDBasedContextPrecision().single_turn_ascore(sample)
    return float(score)


async def calculate_page_recall(
    retrieved_page_ids: set[str],
    reference_page_ids: set[str],
) -> float:
    if not reference_page_ids:
        raise ValueError("Empty reference identifiers")

    if not retrieved_page_ids:
        return 0.0

    sample = SingleTurnSample(
        retrieved_context_ids=list(retrieved_page_ids),
        reference_context_ids=list(reference_page_ids),
    )
    score = await IDBasedContextRecall().single_turn_ascore(sample)
    return float(score)


def calculate_reciprocal_rank(
    search_results: list[SearchResult],
    reference_page_ids: set[str],
) -> float:
    if not reference_page_ids:
        raise ValueError("Empty reference identifiers")

    for position, search_result in enumerate(search_results, start=1):
        page_ids = get_retrieved_page_ids([search_result])

        if page_ids & reference_page_ids:
            return 1 / position

    return 0.0


async def calculate_context_precision(
    question: str,
    reference_answer: str,
    retrieved_contexts: list[str],
    evaluator_llm: InstructorBaseRagasLLM,
) -> float:
    if not reference_answer.strip():
        raise ValueError("Empty reference answer")

    if not retrieved_contexts:
        return 0.0

    scorer = ContextPrecision(llm=evaluator_llm)

    result = await scorer.ascore(
        user_input=question,
        retrieved_contexts=retrieved_contexts,
        reference=reference_answer,
    )

    score = float(result.value)

    if not 0.0 <= score <= 1.0:
        raise ValueError(f"Invalid Context Precision score: {score}")

    return score


async def calculate_context_recall(
    question: str,
    reference_answer: str,
    retrieved_contexts: list[str],
    evaluator_llm: InstructorBaseRagasLLM,
) -> float:
    if not reference_answer.strip():
        raise ValueError("Empty reference answer")

    if not retrieved_contexts:
        return 0.0

    scorer = ContextRecall(llm=evaluator_llm)

    result = await scorer.ascore(
        user_input=question,
        retrieved_contexts=retrieved_contexts,
        reference=reference_answer,
    )

    score = float(result.value)

    if not 0.0 <= score <= 1.0:
        raise ValueError(f"Invalid Context Recall score: {score}")

    return score
