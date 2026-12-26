import pytest

from evaluation.aggregation import (
    summarize_retrieval_results,
    summarize_retrieval_results_by_category,
)
from evaluation.models import (
    QuestionCategory,
    RetrievalEvaluationResult,
    RetrievalEvaluationSummary,
)


def make_result(
    sample_id: str = "q001",
    category: QuestionCategory = QuestionCategory.FACTUAL,
    precision: float = 0.4,
    recall: float = 0.5,
    reciprocal_rank: float = 1.0,
    duration: float = 0.2,
    context_precision: float | None = None,
    context_recall: float | None = None,
) -> RetrievalEvaluationResult:
    return RetrievalEvaluationResult(
        sample_id=sample_id,
        category=category,
        page_precision=precision,
        page_recall=recall,
        reciprocal_rank=reciprocal_rank,
        retrieval_duration_seconds=duration,
        context_precision=context_precision,
        context_recall=context_recall,
    )


@pytest.fixture
def results():
    return [
        make_result(
            sample_id="q001",
            category=QuestionCategory.FACTUAL,
            precision=0.4,
            recall=1.0,
            reciprocal_rank=1.0,
            duration=0.2,
        ),
        make_result(
            sample_id="q002",
            category=QuestionCategory.FACTUAL,
            precision=0.6,
            recall=0.5,
            reciprocal_rank=0.5,
            duration=0.3,
        ),
        make_result(
            sample_id="q003",
            category=QuestionCategory.SEMANTIC,
            precision=0.2,
            recall=0.0,
            reciprocal_rank=0.0,
            duration=0.4,
        ),
    ]


def test_summarize_retrieval_results(results):
    summary = summarize_retrieval_results(results)

    assert isinstance(summary, RetrievalEvaluationSummary)
    assert summary.sample_count == 3
    assert summary.mean_page_precision == pytest.approx(0.4)
    assert summary.mean_page_recall == pytest.approx(0.5)
    assert summary.mean_reciprocal_rank == pytest.approx(0.5)
    assert summary.mean_retrieval_duration_seconds == pytest.approx(0.3)
    assert summary.p50_retrieval_duration_seconds == pytest.approx(0.3)
    assert summary.p95_retrieval_duration_seconds == pytest.approx(0.39)


def test_summarize_retrieval_results_handles_single_result():
    result = make_result(
        precision=0.6,
        recall=0.8,
        reciprocal_rank=0.5,
        duration=0.25,
    )

    summary = summarize_retrieval_results([result])

    assert summary == RetrievalEvaluationSummary(
        sample_count=1,
        mean_page_precision=0.6,
        mean_page_recall=0.8,
        mean_reciprocal_rank=0.5,
        mean_retrieval_duration_seconds=0.25,
        p50_retrieval_duration_seconds=0.25,
        p95_retrieval_duration_seconds=0.25,
        mean_context_precision=None,
        mean_context_recall=None,
    )


def test_summarize_retrieval_results_rejects_empty_input():
    with pytest.raises(ValueError, match="empty list"):
        summarize_retrieval_results([])


def test_summarize_retrieval_results_handles_zero_values():
    results = [
        make_result(
            sample_id=f"q{index}",
            precision=0.0,
            recall=0.0,
            reciprocal_rank=0.0,
            duration=0.0,
        )
        for index in range(3)
    ]

    summary = summarize_retrieval_results(results)

    assert summary.sample_count == 3
    assert summary.mean_page_precision == 0.0
    assert summary.mean_page_recall == 0.0
    assert summary.mean_reciprocal_rank == 0.0
    assert summary.mean_retrieval_duration_seconds == 0.0
    assert summary.p50_retrieval_duration_seconds == 0.0
    assert summary.p95_retrieval_duration_seconds == 0.0


def test_summarize_retrieval_results_handles_identical_durations():
    results = [make_result(sample_id=f"q{index}", duration=0.5) for index in range(5)]

    summary = summarize_retrieval_results(results)

    assert summary.mean_retrieval_duration_seconds == pytest.approx(0.5)
    assert summary.p50_retrieval_duration_seconds == pytest.approx(0.5)
    assert summary.p95_retrieval_duration_seconds == pytest.approx(0.5)


def test_summarize_retrieval_results_calculates_even_sample_median():
    results = [
        make_result(sample_id="q001", duration=0.2),
        make_result(sample_id="q002", duration=0.4),
    ]

    summary = summarize_retrieval_results(results)

    assert summary.p50_retrieval_duration_seconds == pytest.approx(0.3)
    assert summary.p95_retrieval_duration_seconds == pytest.approx(0.39)


def test_summarize_retrieval_results_is_independent_of_order(results):
    original = summarize_retrieval_results(results)
    reversed_summary = summarize_retrieval_results(list(reversed(results)))

    assert original == reversed_summary


def test_summarize_retrieval_results_does_not_modify_input(results):
    original = [result.model_copy(deep=True) for result in results]

    summarize_retrieval_results(results)

    assert results == original


def test_summarize_retrieval_results_preserves_missing_semantic_scores(
    results,
):
    summary = summarize_retrieval_results(results)

    assert summary.mean_context_precision is None
    assert summary.mean_context_recall is None


def test_summarize_retrieval_results_calculates_mean_semantic_scores():
    results = [
        make_result(
            sample_id="q001",
            context_precision=0.8,
            context_recall=1.0,
        ),
        make_result(
            sample_id="q002",
            context_precision=0.4,
            context_recall=0.5,
        ),
    ]

    summary = summarize_retrieval_results(results)

    assert summary.mean_context_precision == pytest.approx(0.6)
    assert summary.mean_context_recall == pytest.approx(0.75)


def test_summarize_retrieval_results_handles_single_semantic_result():
    result = make_result(
        context_precision=0.8,
        context_recall=0.6,
    )

    summary = summarize_retrieval_results([result])

    assert summary.mean_context_precision == pytest.approx(0.8)
    assert summary.mean_context_recall == pytest.approx(0.6)


def test_summarize_retrieval_results_preserves_zero_semantic_scores():
    results = [
        make_result(
            sample_id="q001",
            context_precision=0.0,
            context_recall=0.0,
        ),
        make_result(
            sample_id="q002",
            context_precision=0.0,
            context_recall=0.0,
        ),
    ]

    summary = summarize_retrieval_results(results)

    assert summary.mean_context_precision == 0.0
    assert summary.mean_context_recall == 0.0


def test_summarize_retrieval_results_includes_zero_semantic_scores_in_mean():
    results = [
        make_result(
            sample_id="q001",
            context_precision=0.0,
            context_recall=0.0,
        ),
        make_result(
            sample_id="q002",
            context_precision=1.0,
            context_recall=0.8,
        ),
    ]

    summary = summarize_retrieval_results(results)

    assert summary.mean_context_precision == pytest.approx(0.5)
    assert summary.mean_context_recall == pytest.approx(0.4)


@pytest.mark.parametrize(
    ("context_precision", "context_recall"),
    [
        (None, None),
        (0.5, None),
        (None, 0.5),
    ],
    ids=[
        "missing-both",
        "missing-recall",
        "missing-precision",
    ],
)
def test_summarize_retrieval_results_rejects_partial_semantic_results(
    context_precision,
    context_recall,
):
    results = [
        make_result(
            sample_id="q001",
            context_precision=0.8,
            context_recall=1.0,
        ),
        make_result(
            sample_id="q002",
            context_precision=context_precision,
            context_recall=context_recall,
        ),
    ]

    with pytest.raises(
        ValueError,
        match="Inconsistent semantic evaluation results",
    ):
        summarize_retrieval_results(results)


@pytest.mark.parametrize(
    ("context_precision", "context_recall"),
    [
        (0.5, None),
        (None, 0.5),
    ],
    ids=["precision-only", "recall-only"],
)
def test_summarize_retrieval_results_rejects_incomplete_semantic_metrics(
    context_precision,
    context_recall,
):
    results = [
        make_result(
            context_precision=context_precision,
            context_recall=context_recall,
        )
    ]

    with pytest.raises(
        ValueError,
        match="Inconsistent semantic evaluation results",
    ):
        summarize_retrieval_results(results)


def test_summarize_retrieval_results_by_category(results):
    summaries = summarize_retrieval_results_by_category(results)

    factual = summaries[QuestionCategory.FACTUAL]
    semantic = summaries[QuestionCategory.SEMANTIC]

    assert factual.sample_count == 2
    assert factual.mean_page_precision == pytest.approx(0.5)
    assert factual.mean_page_recall == pytest.approx(0.75)
    assert factual.mean_reciprocal_rank == pytest.approx(0.75)
    assert factual.mean_retrieval_duration_seconds == pytest.approx(0.25)
    assert factual.p50_retrieval_duration_seconds == pytest.approx(0.25)
    assert factual.p95_retrieval_duration_seconds == pytest.approx(0.295)

    assert semantic.sample_count == 1
    assert semantic.mean_page_precision == pytest.approx(0.2)
    assert semantic.mean_page_recall == 0.0
    assert semantic.mean_reciprocal_rank == 0.0
    assert semantic.mean_retrieval_duration_seconds == pytest.approx(0.4)
    assert semantic.p50_retrieval_duration_seconds == pytest.approx(0.4)
    assert semantic.p95_retrieval_duration_seconds == pytest.approx(0.4)


def test_summarize_by_category_includes_only_present_categories(results):
    summaries = summarize_retrieval_results_by_category(results)

    assert set(summaries) == {
        QuestionCategory.FACTUAL,
        QuestionCategory.SEMANTIC,
    }


def test_summarize_by_category_handles_empty_input():
    assert summarize_retrieval_results_by_category([]) == {}


def test_summarize_by_category_handles_single_category(results):
    factual_results = [result for result in results if result.category == QuestionCategory.FACTUAL]

    summaries = summarize_retrieval_results_by_category(factual_results)

    assert summaries == {
        QuestionCategory.FACTUAL: summarize_retrieval_results(factual_results),
    }


def test_summarize_by_category_preserves_total_sample_count(results):
    summaries = summarize_retrieval_results_by_category(results)

    assert sum(summary.sample_count for summary in summaries.values()) == len(results)


def test_summarize_by_category_does_not_modify_input(results):
    original = [result.model_copy(deep=True) for result in results]

    summarize_retrieval_results_by_category(results)

    assert results == original


def test_summarize_by_category_aggregates_semantic_scores():
    results = [
        make_result(
            sample_id="q001",
            category=QuestionCategory.FACTUAL,
            context_precision=0.8,
            context_recall=1.0,
        ),
        make_result(
            sample_id="q002",
            category=QuestionCategory.FACTUAL,
            context_precision=0.6,
            context_recall=0.8,
        ),
        make_result(
            sample_id="q003",
            category=QuestionCategory.SEMANTIC,
            context_precision=0.4,
            context_recall=0.6,
        ),
    ]

    summaries = summarize_retrieval_results_by_category(results)

    factual = summaries[QuestionCategory.FACTUAL]
    semantic = summaries[QuestionCategory.SEMANTIC]

    assert factual.sample_count == 2
    assert factual.mean_context_precision == pytest.approx(0.7)
    assert factual.mean_context_recall == pytest.approx(0.9)

    assert semantic.sample_count == 1
    assert semantic.mean_context_precision == pytest.approx(0.4)
    assert semantic.mean_context_recall == pytest.approx(0.6)


def test_summarize_by_category_preserves_missing_semantic_scores(results):
    summaries = summarize_retrieval_results_by_category(results)

    for summary in summaries.values():
        assert summary.mean_context_precision is None
        assert summary.mean_context_recall is None
