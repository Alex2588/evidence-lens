from collections import defaultdict
from statistics import mean, median, quantiles

from evaluation.models import (
    QuestionCategory,
    RetrievalEvaluationResult,
    RetrievalEvaluationSummary,
)


def summarize_retrieval_results(
    results: list[RetrievalEvaluationResult],
) -> RetrievalEvaluationSummary:
    if not results:
        raise ValueError("Cannot summarize the retrieval results for an empty list")

    durations = [result.retrieval_duration_seconds for result in results]

    p95 = (
        quantiles(durations, n=100, method="inclusive")[94] if len(durations) > 1 else durations[0]
    )

    context_precision_scores = [
        result.context_precision for result in results if result.context_precision is not None
    ]

    context_recall_scores = [
        result.context_recall for result in results if result.context_recall is not None
    ]

    mean_context_precision: float | None = None
    mean_context_recall: float | None = None

    if context_precision_scores or context_recall_scores:
        if len(context_precision_scores) != len(results) or len(context_recall_scores) != len(
            results
        ):
            raise ValueError("Inconsistent semantic evaluation results")

        mean_context_precision = mean(context_precision_scores)
        mean_context_recall = mean(context_recall_scores)

    return RetrievalEvaluationSummary(
        sample_count=len(results),
        mean_page_precision=mean(result.page_precision for result in results),
        mean_page_recall=mean(result.page_recall for result in results),
        mean_reciprocal_rank=mean(result.reciprocal_rank for result in results),
        mean_retrieval_duration_seconds=mean(durations),
        p50_retrieval_duration_seconds=median(durations),
        p95_retrieval_duration_seconds=p95,
        mean_context_precision=mean_context_precision,
        mean_context_recall=mean_context_recall,
    )


def summarize_retrieval_results_by_category(
    results: list[RetrievalEvaluationResult],
) -> dict[QuestionCategory, RetrievalEvaluationSummary]:
    grouped_results: dict[QuestionCategory, list[RetrievalEvaluationResult]] = defaultdict(list)

    for result in results:
        grouped_results[result.category].append(result)

    return {
        category: summarize_retrieval_results(category_results)
        for category, category_results in grouped_results.items()
    }
