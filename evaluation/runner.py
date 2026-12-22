import time

from evaluation.metrics.retrieval import (
    calculate_page_precision,
    calculate_page_recall,
    calculate_reciprocal_rank,
    get_reference_page_ids,
    get_retrieved_page_ids,
)
from evaluation.models import EvaluationSample, RetrievalEvaluationResult
from evidence_lens.models import RetrievalOptions
from evidence_lens.retrieval.protocols import Retriever


async def evaluate_retrieval_sample(
    sample: EvaluationSample,
    retriever: Retriever,
    options: RetrievalOptions,
) -> RetrievalEvaluationResult:
    if not sample.reference_evidence:
        raise ValueError(f"Sample {sample.id} has no reference evidence")

    start = time.perf_counter()
    search_results = retriever.retrieve(query=sample.question, options=options)
    retrieval_duration_seconds = time.perf_counter() - start

    reference_page_ids = get_reference_page_ids(
        reference_evidence=sample.reference_evidence,
    )
    retrieved_page_ids = get_retrieved_page_ids(
        search_results=search_results,
    )

    page_precision = await calculate_page_precision(
        retrieved_page_ids=retrieved_page_ids,
        reference_page_ids=reference_page_ids,
    )

    page_recall = await calculate_page_recall(
        retrieved_page_ids=retrieved_page_ids,
        reference_page_ids=reference_page_ids,
    )

    reciprocal_rank = calculate_reciprocal_rank(
        search_results=search_results,
        reference_page_ids=reference_page_ids,
    )

    return RetrievalEvaluationResult(
        sample_id=sample.id,
        category=sample.category,
        page_precision=page_precision,
        page_recall=page_recall,
        reciprocal_rank=reciprocal_rank,
        retrieval_duration_seconds=retrieval_duration_seconds,
    )


async def evaluate_retrieval_dataset(
    samples: list[EvaluationSample],
    retriever: Retriever,
    options: RetrievalOptions,
) -> list[RetrievalEvaluationResult]:
    evaluation_results: list[RetrievalEvaluationResult] = []

    for sample in samples:
        if not sample.reference_evidence:
            continue

        sample_evaluation = await evaluate_retrieval_sample(
            sample=sample, retriever=retriever, options=options
        )
        evaluation_results.append(sample_evaluation)

    return evaluation_results
