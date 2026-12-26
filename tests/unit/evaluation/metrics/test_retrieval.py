import asyncio
from types import SimpleNamespace
from unittest.mock import create_autospec, patch
from uuid import uuid4

import pytest
from ragas.llms import InstructorBaseRagasLLM

from evaluation.metrics.retrieval import (
    calculate_context_precision,
    calculate_context_recall,
    calculate_page_precision,
    calculate_page_recall,
    calculate_reciprocal_rank,
    get_reference_page_ids,
    get_retrieved_page_ids,
)
from evaluation.models import ReferenceEvidence
from evidence_lens.models import DocumentChunk, SearchResult

_MODULE = "evaluation.metrics.retrieval"

_QUESTION = "What is the recovery target for Document Index?"
_REFERENCE_ANSWER = "The recovery target is 60 minutes."
_RETRIEVED_CONTEXTS = [
    "Document Index has a recovery target of 60 minutes.",
    "The platform team owns API Gateway.",
]


def make_reference_evidence(
    source: str,
    page_numbers: list[int],
) -> ReferenceEvidence:
    return ReferenceEvidence(
        source=source,
        page_numbers=page_numbers,
        text="Reference evidence",
    )


def make_search_result(
    source: str,
    page_numbers: list[int],
    score: float = 0.8,
) -> SearchResult:
    return SearchResult(
        chunk_id=uuid4(),
        document_id=uuid4(),
        score=score,
        chunk=DocumentChunk(
            text="Sample text",
            contextualized_text="Sample text",
            source=source,
            page_numbers=page_numbers,
            headings=[],
            chunk_index=0,
        ),
    )


@pytest.fixture
def evaluator_llm():
    return create_autospec(
        InstructorBaseRagasLLM,
        instance=True,
        spec_set=True,
    )


@pytest.fixture(
    params=[
        (calculate_context_precision, "ContextPrecision"),
        (calculate_context_recall, "ContextRecall"),
    ],
    ids=["context-precision", "context-recall"],
)
def context_metric(request):
    calculate, scorer_name = request.param

    with patch(f"{_MODULE}.{scorer_name}", autospec=True) as scorer_class:
        yield calculate, scorer_class


# Reference page identifiers


def test_get_reference_page_ids():
    evidence = [
        make_reference_evidence("first.pdf", [1, 2]),
        make_reference_evidence("second.pdf", [3]),
    ]

    assert get_reference_page_ids(evidence) == {
        "first.pdf:1",
        "first.pdf:2",
        "second.pdf:3",
    }


def test_get_reference_page_ids_deduplicates_pages():
    evidence = [
        make_reference_evidence("first.pdf", [1, 2]),
        make_reference_evidence("first.pdf", [2, 3]),
    ]

    assert get_reference_page_ids(evidence) == {
        "first.pdf:1",
        "first.pdf:2",
        "first.pdf:3",
    }


def test_get_reference_page_ids_distinguishes_sources():
    evidence = [
        make_reference_evidence("first.pdf", [1]),
        make_reference_evidence("second.pdf", [1]),
    ]

    assert get_reference_page_ids(evidence) == {
        "first.pdf:1",
        "second.pdf:1",
    }


def test_get_reference_page_ids_handles_empty_input():
    assert get_reference_page_ids([]) == set()


# Retrieved page identifiers


def test_get_retrieved_page_ids():
    results = [
        make_search_result("first.pdf", [1, 2]),
        make_search_result("second.pdf", [3]),
    ]

    assert get_retrieved_page_ids(results) == {
        "first.pdf:1",
        "first.pdf:2",
        "second.pdf:3",
    }


def test_get_retrieved_page_ids_deduplicates_pages():
    results = [
        make_search_result("first.pdf", [1, 2]),
        make_search_result("first.pdf", [2, 3]),
    ]

    assert get_retrieved_page_ids(results) == {
        "first.pdf:1",
        "first.pdf:2",
        "first.pdf:3",
    }


def test_get_retrieved_page_ids_distinguishes_sources():
    results = [
        make_search_result("first.pdf", [1]),
        make_search_result("second.pdf", [1]),
    ]

    assert get_retrieved_page_ids(results) == {
        "first.pdf:1",
        "second.pdf:1",
    }


def test_get_retrieved_page_ids_handles_empty_input():
    assert get_retrieved_page_ids([]) == set()


# Page Precision and Page Recall


@pytest.mark.parametrize(
    ("retrieved_ids", "reference_ids", "precision", "recall"),
    [
        (
            {"a", "b"},
            {"a", "b"},
            1.0,
            1.0,
        ),
        (
            {"a", "b", "c", "d"},
            {"a", "b"},
            0.5,
            1.0,
        ),
        (
            {"a", "b"},
            {"a", "b", "c", "d"},
            1.0,
            0.5,
        ),
        (
            {"a", "b", "c"},
            {"a", "d"},
            1 / 3,
            0.5,
        ),
        (
            {"a", "b"},
            {"c", "d"},
            0.0,
            0.0,
        ),
        (
            set(),
            {"a", "b"},
            0.0,
            0.0,
        ),
    ],
    ids=[
        "perfect-match",
        "partial-precision",
        "partial-recall",
        "partial-overlap",
        "no-overlap",
        "empty-retrieval",
    ],
)
def test_page_precision_and_recall(
    retrieved_ids,
    reference_ids,
    precision,
    recall,
):
    actual_precision = asyncio.run(
        calculate_page_precision(
            retrieved_page_ids=retrieved_ids,
            reference_page_ids=reference_ids,
        )
    )

    actual_recall = asyncio.run(
        calculate_page_recall(
            retrieved_page_ids=retrieved_ids,
            reference_page_ids=reference_ids,
        )
    )

    assert actual_precision == pytest.approx(precision)
    assert actual_recall == pytest.approx(recall)


@pytest.mark.parametrize(
    "metric",
    [
        calculate_page_precision,
        calculate_page_recall,
    ],
    ids=["precision", "recall"],
)
@pytest.mark.parametrize(
    "retrieved_ids",
    [{"a"}, set()],
    ids=["non-empty-retrieval", "empty-retrieval"],
)
def test_page_metrics_reject_empty_reference(metric, retrieved_ids):
    with pytest.raises(ValueError, match="Empty reference identifiers"):
        asyncio.run(
            metric(
                retrieved_page_ids=retrieved_ids,
                reference_page_ids=set(),
            )
        )


# Reciprocal Rank


@pytest.mark.parametrize("rank", [1, 2, 3, 4, 5])
def test_reciprocal_rank_returns_first_relevant_position(rank):
    results = [make_search_result("sample.pdf", [page]) for page in range(1, 6)]

    score = calculate_reciprocal_rank(
        search_results=results,
        reference_page_ids={f"sample.pdf:{rank}"},
    )

    assert score == pytest.approx(1 / rank)


def test_reciprocal_rank_uses_first_relevant_result():
    results = [
        make_search_result("sample.pdf", [1]),
        make_search_result("sample.pdf", [2]),
        make_search_result("sample.pdf", [3]),
    ]

    score = calculate_reciprocal_rank(
        search_results=results,
        reference_page_ids={"sample.pdf:2", "sample.pdf:3"},
    )

    assert score == pytest.approx(0.5)


def test_reciprocal_rank_matches_any_page_in_chunk():
    results = [
        make_search_result("sample.pdf", [1, 2]),
        make_search_result("sample.pdf", [3, 4, 5]),
    ]

    score = calculate_reciprocal_rank(
        search_results=results,
        reference_page_ids={"sample.pdf:4"},
    )

    assert score == pytest.approx(0.5)


def test_reciprocal_rank_distinguishes_sources():
    results = [
        make_search_result("first.pdf", [1]),
        make_search_result("second.pdf", [1]),
    ]

    score = calculate_reciprocal_rank(
        search_results=results,
        reference_page_ids={"second.pdf:1"},
    )

    assert score == pytest.approx(0.5)


def test_reciprocal_rank_preserves_input_order():
    results = [
        make_search_result("sample.pdf", [1], score=0.2),
        make_search_result("sample.pdf", [2], score=0.9),
    ]

    score = calculate_reciprocal_rank(
        search_results=results,
        reference_page_ids={"sample.pdf:2"},
    )

    assert score == pytest.approx(0.5)


def test_reciprocal_rank_returns_zero_without_relevant_results():
    results = [
        make_search_result("sample.pdf", [1]),
        make_search_result("sample.pdf", [2]),
    ]

    assert (
        calculate_reciprocal_rank(
            search_results=results,
            reference_page_ids={"sample.pdf:3"},
        )
        == 0.0
    )


def test_reciprocal_rank_handles_empty_retrieval():
    assert (
        calculate_reciprocal_rank(
            search_results=[],
            reference_page_ids={"sample.pdf:1"},
        )
        == 0.0
    )


@pytest.mark.parametrize("has_results", [True, False])
def test_reciprocal_rank_rejects_empty_reference(has_results):
    results = [make_search_result("sample.pdf", [1])] if has_results else []

    with pytest.raises(ValueError, match="Empty reference identifiers"):
        calculate_reciprocal_rank(
            search_results=results,
            reference_page_ids=set(),
        )


# Context Precision and Context Recall


@pytest.mark.parametrize("score", [0.0, 0.5, 1.0])
def test_context_metric_returns_score(
    context_metric,
    evaluator_llm,
    score,
):
    calculate, scorer_class = context_metric
    scorer = scorer_class.return_value

    scorer.ascore.return_value = SimpleNamespace(value=score)

    result = asyncio.run(
        calculate(
            question=_QUESTION,
            reference_answer=_REFERENCE_ANSWER,
            retrieved_contexts=_RETRIEVED_CONTEXTS,
            evaluator_llm=evaluator_llm,
        )
    )

    assert result == pytest.approx(score)


def test_context_metric_initializes_scorer_with_evaluator(
    context_metric,
    evaluator_llm,
):
    calculate, scorer_class = context_metric

    scorer_class.return_value.ascore.return_value = SimpleNamespace(
        value=0.5,
    )

    asyncio.run(
        calculate(
            question=_QUESTION,
            reference_answer=_REFERENCE_ANSWER,
            retrieved_contexts=_RETRIEVED_CONTEXTS,
            evaluator_llm=evaluator_llm,
        )
    )

    scorer_class.assert_called_once_with(llm=evaluator_llm)


def test_context_metric_forwards_evaluation_inputs(
    context_metric,
    evaluator_llm,
):
    calculate, scorer_class = context_metric
    scorer = scorer_class.return_value

    scorer.ascore.return_value = SimpleNamespace(value=0.5)

    asyncio.run(
        calculate(
            question=_QUESTION,
            reference_answer=_REFERENCE_ANSWER,
            retrieved_contexts=_RETRIEVED_CONTEXTS,
            evaluator_llm=evaluator_llm,
        )
    )

    scorer.ascore.assert_awaited_once_with(
        user_input=_QUESTION,
        retrieved_contexts=_RETRIEVED_CONTEXTS,
        reference=_REFERENCE_ANSWER,
    )


def test_context_metric_returns_zero_for_empty_context(
    context_metric,
    evaluator_llm,
):
    calculate, scorer_class = context_metric

    result = asyncio.run(
        calculate(
            question=_QUESTION,
            reference_answer=_REFERENCE_ANSWER,
            retrieved_contexts=[],
            evaluator_llm=evaluator_llm,
        )
    )

    assert result == 0.0
    scorer_class.assert_not_called()


@pytest.mark.parametrize("reference_answer", ["", "   ", "\n"])
def test_context_metric_rejects_blank_reference_answer(
    context_metric,
    evaluator_llm,
    reference_answer,
):
    calculate, scorer_class = context_metric

    with pytest.raises(ValueError, match="Empty reference answer"):
        asyncio.run(
            calculate(
                question=_QUESTION,
                reference_answer=reference_answer,
                retrieved_contexts=_RETRIEVED_CONTEXTS,
                evaluator_llm=evaluator_llm,
            )
        )

    scorer_class.assert_not_called()


@pytest.mark.parametrize(
    "score",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
    ids=[
        "negative",
        "above-one",
        "nan",
        "positive-infinity",
        "negative-infinity",
    ],
)
def test_context_metric_rejects_invalid_score(
    context_metric,
    evaluator_llm,
    score,
):
    calculate, scorer_class = context_metric

    scorer_class.return_value.ascore.return_value = SimpleNamespace(
        value=score,
    )

    with pytest.raises(ValueError, match="Invalid Context"):
        asyncio.run(
            calculate(
                question=_QUESTION,
                reference_answer=_REFERENCE_ANSWER,
                retrieved_contexts=_RETRIEVED_CONTEXTS,
                evaluator_llm=evaluator_llm,
            )
        )


def test_context_metric_propagates_evaluator_error(
    context_metric,
    evaluator_llm,
):
    calculate, scorer_class = context_metric

    scorer_class.return_value.ascore.side_effect = RuntimeError("Evaluator unavailable")

    with pytest.raises(RuntimeError, match="Evaluator unavailable"):
        asyncio.run(
            calculate(
                question=_QUESTION,
                reference_answer=_REFERENCE_ANSWER,
                retrieved_contexts=_RETRIEVED_CONTEXTS,
                evaluator_llm=evaluator_llm,
            )
        )
