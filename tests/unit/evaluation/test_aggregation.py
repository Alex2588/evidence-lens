import pytest

from evaluation.aggregation import (
    summarize_generation_results,
    summarize_generation_results_by_category,
    summarize_retrieval_results,
    summarize_retrieval_results_by_category,
)
from evaluation.models import (
    GenerationEvaluationResult,
    GenerationEvaluationSummary,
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


def make_generation_result(
    sample_id: str = "q001",
    answerable: bool = True,
    abstained: bool = False,
    faithfulness: float = 0.9,
    correctness: float = 0.8,
    relevancy: float = 0.85,
    duration: float = 0.2,
) -> GenerationEvaluationResult:
    return GenerationEvaluationResult(
        sample_id=sample_id,
        category=(QuestionCategory.FACTUAL if answerable else QuestionCategory.UNANSWERABLE),
        answer="Insufficient context." if abstained else "Sample answer.",
        answerable=answerable,
        abstained=abstained,
        faithfulness=None if abstained else faithfulness,
        answer_correctness=(correctness if answerable and not abstained else None),
        answer_relevancy=None if abstained else relevancy,
        abstention_accuracy=1.0 if answerable != abstained else 0.0,
        rag_duration_seconds=duration,
    )


@pytest.fixture
def generation_results():
    return [
        make_generation_result(
            sample_id="q001",
            faithfulness=0.9,
            correctness=0.8,
            relevancy=0.85,
            duration=0.1,
        ),
        make_generation_result(
            sample_id="q002",
            abstained=True,
            duration=0.2,
        ),
        make_generation_result(
            sample_id="q003",
            answerable=False,
            faithfulness=0.0,
            relevancy=0.7,
            duration=0.3,
        ),
        make_generation_result(
            sample_id="q004",
            answerable=False,
            abstained=True,
            duration=0.4,
        ),
    ]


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


def test_summarize_generation_results(generation_results):
    summary = summarize_generation_results(generation_results)

    assert isinstance(summary, GenerationEvaluationSummary)

    assert summary.sample_count == 4
    assert summary.answerable_count == 2
    assert summary.answered_count == 2
    assert summary.abstained_count == 2

    assert summary.faithfulness_count == 2
    assert summary.answer_correctness_count == 1
    assert summary.answer_relevancy_count == 2

    assert summary.mean_faithfulness == pytest.approx(0.45)
    assert summary.mean_answer_correctness == pytest.approx(0.8)
    assert summary.mean_answer_relevancy == pytest.approx(0.775)
    assert summary.mean_abstention_accuracy == pytest.approx(0.5)

    assert summary.mean_rag_duration_seconds == pytest.approx(0.25)
    assert summary.p50_rag_duration_seconds == pytest.approx(0.25)
    assert summary.p95_rag_duration_seconds == pytest.approx(0.385)


def test_summarize_generation_results_rejects_empty_input():
    with pytest.raises(ValueError, match="empty list"):
        summarize_generation_results([])


def test_summarize_generation_results_handles_single_result():
    result = make_generation_result(duration=0.25)

    summary = summarize_generation_results([result])

    assert summary == GenerationEvaluationSummary(
        sample_count=1,
        answerable_count=1,
        answered_count=1,
        abstained_count=0,
        faithfulness_count=1,
        answer_correctness_count=1,
        answer_relevancy_count=1,
        mean_faithfulness=0.9,
        mean_answer_correctness=0.8,
        mean_answer_relevancy=0.85,
        mean_abstention_accuracy=1.0,
        mean_rag_duration_seconds=0.25,
        p50_rag_duration_seconds=0.25,
        p95_rag_duration_seconds=0.25,
    )


def test_summarize_generation_results_handles_all_abstained():
    results = [
        make_generation_result(
            sample_id="q001",
            answerable=True,
            abstained=True,
        ),
        make_generation_result(
            sample_id="q002",
            answerable=False,
            abstained=True,
        ),
    ]

    summary = summarize_generation_results(results)

    assert summary.sample_count == 2
    assert summary.answerable_count == 1
    assert summary.answered_count == 0
    assert summary.abstained_count == 2

    assert summary.faithfulness_count == 0
    assert summary.answer_correctness_count == 0
    assert summary.answer_relevancy_count == 0

    assert summary.mean_faithfulness is None
    assert summary.mean_answer_correctness is None
    assert summary.mean_answer_relevancy is None
    assert summary.mean_abstention_accuracy == pytest.approx(0.5)


def test_summarize_generation_results_handles_unanswerable_answered_samples():
    results = [
        make_generation_result(
            sample_id="q001",
            answerable=False,
            faithfulness=0.4,
            relevancy=0.8,
        ),
        make_generation_result(
            sample_id="q002",
            answerable=False,
            faithfulness=0.6,
            relevancy=0.6,
        ),
    ]

    summary = summarize_generation_results(results)

    assert summary.answerable_count == 0
    assert summary.answered_count == 2
    assert summary.abstained_count == 0

    assert summary.faithfulness_count == 2
    assert summary.answer_correctness_count == 0
    assert summary.answer_relevancy_count == 2

    assert summary.mean_faithfulness == pytest.approx(0.5)
    assert summary.mean_answer_correctness is None
    assert summary.mean_answer_relevancy == pytest.approx(0.7)
    assert summary.mean_abstention_accuracy == 0.0


def test_summarize_generation_results_preserves_zero_scores():
    results = [
        make_generation_result(
            sample_id=f"q{index}",
            faithfulness=0.0,
            correctness=0.0,
            relevancy=0.0,
            duration=0.0,
        )
        for index in range(3)
    ]

    summary = summarize_generation_results(results)

    assert summary.faithfulness_count == 3
    assert summary.answer_correctness_count == 3
    assert summary.answer_relevancy_count == 3

    assert summary.mean_faithfulness == 0.0
    assert summary.mean_answer_correctness == 0.0
    assert summary.mean_answer_relevancy == 0.0

    assert summary.mean_rag_duration_seconds == 0.0
    assert summary.p50_rag_duration_seconds == 0.0
    assert summary.p95_rag_duration_seconds == 0.0


def test_summarize_generation_results_preserves_negative_scores():
    results = [
        make_generation_result(
            sample_id="q001",
            correctness=-0.25,
            relevancy=-1.0,
        ),
        make_generation_result(
            sample_id="q002",
            correctness=0.0,
            relevancy=0.0,
        ),
    ]

    summary = summarize_generation_results(results)

    assert summary.answer_correctness_count == 2
    assert summary.answer_relevancy_count == 2

    assert summary.mean_answer_correctness == pytest.approx(-0.125)
    assert summary.mean_answer_relevancy == pytest.approx(-0.5)


def test_summarize_generation_results_handles_all_incorrect_decisions():
    results = [
        make_generation_result(
            sample_id="q001",
            answerable=True,
            abstained=True,
        ),
        make_generation_result(
            sample_id="q002",
            answerable=False,
            abstained=False,
        ),
    ]

    summary = summarize_generation_results(results)

    assert summary.mean_abstention_accuracy == 0.0


def test_summarize_generation_results_is_independent_of_order(
    generation_results,
):
    original = summarize_generation_results(generation_results)

    reversed_summary = summarize_generation_results(list(reversed(generation_results)))

    assert original == reversed_summary


def test_summarize_generation_results_does_not_modify_input(
    generation_results,
):
    original = [result.model_copy(deep=True) for result in generation_results]

    summarize_generation_results(generation_results)

    assert generation_results == original


def test_summarize_generation_results_by_category(generation_results):
    summaries = summarize_generation_results_by_category(generation_results)

    factual = summaries[QuestionCategory.FACTUAL]
    unanswerable = summaries[QuestionCategory.UNANSWERABLE]

    assert factual.sample_count == 2
    assert factual.answerable_count == 2
    assert factual.answered_count == 1
    assert factual.abstained_count == 1

    assert factual.faithfulness_count == 1
    assert factual.answer_correctness_count == 1
    assert factual.answer_relevancy_count == 1

    assert factual.mean_faithfulness == pytest.approx(0.9)
    assert factual.mean_answer_correctness == pytest.approx(0.8)
    assert factual.mean_answer_relevancy == pytest.approx(0.85)
    assert factual.mean_abstention_accuracy == pytest.approx(0.5)

    assert unanswerable.sample_count == 2
    assert unanswerable.answerable_count == 0
    assert unanswerable.answered_count == 1
    assert unanswerable.abstained_count == 1

    assert unanswerable.faithfulness_count == 1
    assert unanswerable.answer_correctness_count == 0
    assert unanswerable.answer_relevancy_count == 1

    assert unanswerable.mean_faithfulness == 0.0
    assert unanswerable.mean_answer_correctness is None
    assert unanswerable.mean_answer_relevancy == pytest.approx(0.7)
    assert unanswerable.mean_abstention_accuracy == pytest.approx(0.5)


def test_summarize_generation_by_category_handles_empty_input():
    assert summarize_generation_results_by_category([]) == {}


def test_summarize_generation_by_category_includes_only_present_categories(
    generation_results,
):
    summaries = summarize_generation_results_by_category(generation_results)

    assert set(summaries) == {
        QuestionCategory.FACTUAL,
        QuestionCategory.UNANSWERABLE,
    }


def test_summarize_generation_by_category_handles_single_category(
    generation_results,
):
    factual_results = [
        result for result in generation_results if result.category == QuestionCategory.FACTUAL
    ]

    summaries = summarize_generation_results_by_category(factual_results)

    assert summaries == {
        QuestionCategory.FACTUAL: summarize_generation_results(factual_results),
    }


def test_summarize_generation_by_category_preserves_total_sample_count(
    generation_results,
):
    summaries = summarize_generation_results_by_category(generation_results)

    assert sum(summary.sample_count for summary in summaries.values()) == len(generation_results)


def test_summarize_generation_by_category_does_not_modify_input(
    generation_results,
):
    original = [result.model_copy(deep=True) for result in generation_results]

    summarize_generation_results_by_category(generation_results)

    assert generation_results == original
