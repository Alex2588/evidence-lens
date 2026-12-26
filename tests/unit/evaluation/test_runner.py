import asyncio
from unittest.mock import call, create_autospec, patch
from uuid import uuid4

import pytest
from ragas.llms import InstructorBaseRagasLLM

from evaluation.models import (
    EvaluationSample,
    QuestionCategory,
    ReferenceEvidence,
    RetrievalEvaluationResult,
)
from evaluation.runner import (
    evaluate_retrieval_dataset,
    evaluate_retrieval_sample,
)
from evidence_lens.models import DocumentChunk, RetrievalOptions, SearchResult
from evidence_lens.retrieval.protocols import Retriever

_MODULE = "evaluation.runner"


def make_sample(
    sample_id: str = "q001",
    category: QuestionCategory = QuestionCategory.FACTUAL,
) -> EvaluationSample:
    return EvaluationSample(
        id=sample_id,
        question=f"Question {sample_id}",
        category=category,
        reference_answer="Reference answer",
        reference_evidence=[
            ReferenceEvidence(
                source="sample.pdf",
                page_numbers=[2, 3, 4, 5],
                text="Reference evidence",
            )
        ],
    )


def make_unanswerable_sample(
    sample_id: str = "q002",
    category: QuestionCategory = QuestionCategory.UNANSWERABLE,
) -> EvaluationSample:
    return EvaluationSample(
        id=sample_id,
        question=f"Question {sample_id}",
        category=category,
        reference_answer=None,
        reference_evidence=[],
    )


def make_search_result(
    source: str,
    page_numbers: list[int],
) -> SearchResult:
    text = f"Sample text for pages {page_numbers}"

    return SearchResult(
        chunk_id=uuid4(),
        document_id=uuid4(),
        score=0.8,
        chunk=DocumentChunk(
            text=text,
            contextualized_text=f"Sample heading\n{text}",
            source=source,
            page_numbers=page_numbers,
            headings=["Sample heading"],
            chunk_index=0,
        ),
    )


@pytest.fixture
def search_results():
    return [
        make_search_result("sample.pdf", [1]),
        make_search_result("sample.pdf", [2, 3]),
    ]


@pytest.fixture
def retriever(search_results):
    instance = create_autospec(
        Retriever,
        instance=True,
        spec_set=True,
    )
    instance.retrieve.return_value = search_results

    return instance


@pytest.fixture
def options():
    return RetrievalOptions(limit=5)


@pytest.fixture
def evaluator_llm():
    return create_autospec(
        InstructorBaseRagasLLM,
        instance=True,
        spec_set=True,
    )


@pytest.fixture
def semantic_metrics():
    with (
        patch(
            f"{_MODULE}.calculate_context_precision",
            autospec=True,
            return_value=0.8,
        ) as precision,
        patch(
            f"{_MODULE}.calculate_context_recall",
            autospec=True,
            return_value=1.0,
        ) as recall,
    ):
        yield precision, recall


def test_evaluate_retrieval_sample(retriever, options):
    sample = make_sample()

    result = asyncio.run(
        evaluate_retrieval_sample(
            sample=sample,
            retriever=retriever,
            options=options,
        )
    )

    assert isinstance(result, RetrievalEvaluationResult)
    assert result.sample_id == sample.id
    assert result.category == sample.category
    assert result.page_precision == pytest.approx(2 / 3)
    assert result.page_recall == pytest.approx(0.5)
    assert result.reciprocal_rank == pytest.approx(0.5)
    assert result.retrieval_duration_seconds >= 0

    retriever.retrieve.assert_called_once_with(
        query=sample.question,
        options=options,
    )


def test_evaluate_retrieval_sample_measures_retrieval_duration(
    retriever,
    options,
):
    with patch(f"{_MODULE}.time") as clock:
        clock.perf_counter.side_effect = [10.0, 10.25]

        result = asyncio.run(
            evaluate_retrieval_sample(
                sample=make_sample(),
                retriever=retriever,
                options=options,
            )
        )

    assert result.retrieval_duration_seconds == pytest.approx(0.25)
    assert clock.perf_counter.call_count == 2


def test_evaluate_retrieval_sample_handles_empty_results(
    retriever,
    options,
):
    retriever.retrieve.return_value = []

    result = asyncio.run(
        evaluate_retrieval_sample(
            sample=make_sample(),
            retriever=retriever,
            options=options,
        )
    )

    assert result.page_precision == 0.0
    assert result.page_recall == 0.0
    assert result.reciprocal_rank == 0.0
    assert result.context_precision is None
    assert result.context_recall is None


def test_evaluate_retrieval_sample_rejects_missing_reference_evidence(
    retriever,
    options,
):
    sample = make_unanswerable_sample()

    with pytest.raises(ValueError, match="has no reference evidence"):
        asyncio.run(
            evaluate_retrieval_sample(
                sample=sample,
                retriever=retriever,
                options=options,
            )
        )

    retriever.retrieve.assert_not_called()


def test_evaluate_retrieval_sample_propagates_retrieval_error(
    retriever,
    options,
):
    retriever.retrieve.side_effect = RuntimeError("Retrieval failed")

    with pytest.raises(RuntimeError, match="Retrieval failed"):
        asyncio.run(
            evaluate_retrieval_sample(
                sample=make_sample(),
                retriever=retriever,
                options=options,
            )
        )


def test_evaluate_retrieval_sample_propagates_metric_error(
    retriever,
    options,
):
    with (
        patch(
            f"{_MODULE}.calculate_page_precision",
            autospec=True,
            side_effect=RuntimeError("Metric calculation failed"),
        ),
        pytest.raises(RuntimeError, match="Metric calculation failed"),
    ):
        asyncio.run(
            evaluate_retrieval_sample(
                sample=make_sample(),
                retriever=retriever,
                options=options,
            )
        )


def test_evaluate_retrieval_sample_skips_semantic_metrics_without_evaluator(
    retriever,
    options,
    semantic_metrics,
):
    precision, recall = semantic_metrics

    result = asyncio.run(
        evaluate_retrieval_sample(
            sample=make_sample(),
            retriever=retriever,
            options=options,
        )
    )

    assert result.context_precision is None
    assert result.context_recall is None

    precision.assert_not_awaited()
    recall.assert_not_awaited()


def test_evaluate_retrieval_sample_includes_semantic_scores(
    retriever,
    options,
    evaluator_llm,
    semantic_metrics,
):
    result = asyncio.run(
        evaluate_retrieval_sample(
            sample=make_sample(),
            retriever=retriever,
            options=options,
            evaluator_llm=evaluator_llm,
        )
    )

    assert result.context_precision == pytest.approx(0.8)
    assert result.context_recall == pytest.approx(1.0)


def test_evaluate_retrieval_sample_preserves_deterministic_scores(
    retriever,
    options,
    evaluator_llm,
    semantic_metrics,
):
    sample = make_sample()

    deterministic = asyncio.run(
        evaluate_retrieval_sample(
            sample=sample,
            retriever=retriever,
            options=options,
        )
    )

    semantic = asyncio.run(
        evaluate_retrieval_sample(
            sample=sample,
            retriever=retriever,
            options=options,
            evaluator_llm=evaluator_llm,
        )
    )

    assert semantic.page_precision == deterministic.page_precision
    assert semantic.page_recall == deterministic.page_recall
    assert semantic.reciprocal_rank == deterministic.reciprocal_rank


def test_evaluate_retrieval_sample_retrieves_once_with_evaluator(
    retriever,
    options,
    evaluator_llm,
    semantic_metrics,
):
    sample = make_sample()

    asyncio.run(
        evaluate_retrieval_sample(
            sample=sample,
            retriever=retriever,
            options=options,
            evaluator_llm=evaluator_llm,
        )
    )

    retriever.retrieve.assert_called_once_with(
        query=sample.question,
        options=options,
    )


def test_evaluate_retrieval_sample_forwards_ranked_contexts(
    retriever,
    options,
    evaluator_llm,
    search_results,
    semantic_metrics,
):
    sample = make_sample()
    precision, recall = semantic_metrics

    asyncio.run(
        evaluate_retrieval_sample(
            sample=sample,
            retriever=retriever,
            options=options,
            evaluator_llm=evaluator_llm,
        )
    )

    expected_contexts = [result.chunk.contextualized_text for result in search_results]

    for metric in (precision, recall):
        metric.assert_awaited_once_with(
            question=sample.question,
            reference_answer=sample.reference_answer,
            retrieved_contexts=expected_contexts,
            evaluator_llm=evaluator_llm,
        )


def test_evaluate_retrieval_sample_handles_empty_results_with_evaluator(
    retriever,
    options,
    evaluator_llm,
):
    retriever.retrieve.return_value = []

    result = asyncio.run(
        evaluate_retrieval_sample(
            sample=make_sample(),
            retriever=retriever,
            options=options,
            evaluator_llm=evaluator_llm,
        )
    )

    assert result.page_precision == 0.0
    assert result.page_recall == 0.0
    assert result.reciprocal_rank == 0.0
    assert result.context_precision == 0.0
    assert result.context_recall == 0.0


@pytest.mark.parametrize(
    "metric_index",
    [0, 1],
    ids=["precision", "recall"],
)
def test_evaluate_retrieval_sample_propagates_semantic_metric_error(
    retriever,
    options,
    evaluator_llm,
    semantic_metrics,
    metric_index,
):
    semantic_metrics[metric_index].side_effect = RuntimeError("Semantic evaluation failed")

    with pytest.raises(RuntimeError, match="Semantic evaluation failed"):
        asyncio.run(
            evaluate_retrieval_sample(
                sample=make_sample(),
                retriever=retriever,
                options=options,
                evaluator_llm=evaluator_llm,
            )
        )


def test_evaluate_retrieval_dataset_preserves_sample_order(
    retriever,
    options,
):
    samples = [
        make_sample("q003"),
        make_sample("q001"),
        make_sample("q002"),
    ]

    results = asyncio.run(
        evaluate_retrieval_dataset(
            samples=samples,
            retriever=retriever,
            options=options,
        )
    )

    assert [result.sample_id for result in results] == [
        "q003",
        "q001",
        "q002",
    ]

    assert retriever.retrieve.call_args_list == [
        call(query=sample.question, options=options) for sample in samples
    ]


def test_evaluate_retrieval_dataset_skips_samples_without_evidence(
    retriever,
    options,
):
    samples = [
        make_sample("q001"),
        make_unanswerable_sample("q002"),
        make_sample("q003"),
        make_unanswerable_sample(
            "q004",
            category=QuestionCategory.ADVERSARIAL,
        ),
    ]

    results = asyncio.run(
        evaluate_retrieval_dataset(
            samples=samples,
            retriever=retriever,
            options=options,
        )
    )

    assert [result.sample_id for result in results] == [
        "q001",
        "q003",
    ]

    assert retriever.retrieve.call_args_list == [
        call(query=samples[0].question, options=options),
        call(query=samples[2].question, options=options),
    ]


def test_evaluate_retrieval_dataset_includes_answerable_adversarial_samples(
    retriever,
    options,
):
    sample = make_sample(
        category=QuestionCategory.ADVERSARIAL,
    )

    results = asyncio.run(
        evaluate_retrieval_dataset(
            samples=[sample],
            retriever=retriever,
            options=options,
        )
    )

    assert len(results) == 1
    assert results[0].category == QuestionCategory.ADVERSARIAL

    retriever.retrieve.assert_called_once_with(
        query=sample.question,
        options=options,
    )


def test_evaluate_retrieval_dataset_handles_empty_dataset(
    retriever,
    options,
):
    results = asyncio.run(
        evaluate_retrieval_dataset(
            samples=[],
            retriever=retriever,
            options=options,
        )
    )

    assert results == []
    retriever.retrieve.assert_not_called()


def test_evaluate_retrieval_dataset_handles_no_eligible_samples(
    retriever,
    options,
):
    samples = [
        make_unanswerable_sample("q001"),
        make_unanswerable_sample("q002"),
    ]

    results = asyncio.run(
        evaluate_retrieval_dataset(
            samples=samples,
            retriever=retriever,
            options=options,
        )
    )

    assert results == []
    retriever.retrieve.assert_not_called()


def test_evaluate_retrieval_dataset_stops_on_failure(
    retriever,
    options,
    search_results,
):
    samples = [
        make_sample("q001"),
        make_sample("q002"),
        make_sample("q003"),
    ]

    retriever.retrieve.side_effect = [
        search_results,
        RuntimeError("Retrieval failed"),
        search_results,
    ]

    with pytest.raises(RuntimeError, match="Retrieval failed"):
        asyncio.run(
            evaluate_retrieval_dataset(
                samples=samples,
                retriever=retriever,
                options=options,
            )
        )

    assert retriever.retrieve.call_args_list == [
        call(query=samples[0].question, options=options),
        call(query=samples[1].question, options=options),
    ]


def test_evaluate_retrieval_dataset_forwards_evaluator_to_all_eligible_samples(
    retriever,
    options,
    evaluator_llm,
    semantic_metrics,
):
    precision, recall = semantic_metrics

    samples = [
        make_sample("q001"),
        make_sample("q002"),
    ]

    results = asyncio.run(
        evaluate_retrieval_dataset(
            samples=samples,
            retriever=retriever,
            options=options,
            evaluator_llm=evaluator_llm,
        )
    )

    assert [result.sample_id for result in results] == ["q001", "q002"]
    assert all(result.context_precision == 0.8 for result in results)
    assert all(result.context_recall == 1.0 for result in results)

    assert precision.await_count == 2
    assert recall.await_count == 2
    assert retriever.retrieve.call_count == 2


def test_evaluate_retrieval_dataset_skips_ineligible_samples_with_evaluator(
    retriever,
    options,
    evaluator_llm,
    semantic_metrics,
):
    precision, recall = semantic_metrics

    samples = [
        make_sample("q001"),
        make_unanswerable_sample("q002"),
        make_unanswerable_sample(
            "q003",
            category=QuestionCategory.ADVERSARIAL,
        ),
    ]

    results = asyncio.run(
        evaluate_retrieval_dataset(
            samples=samples,
            retriever=retriever,
            options=options,
            evaluator_llm=evaluator_llm,
        )
    )

    assert [result.sample_id for result in results] == ["q001"]

    retriever.retrieve.assert_called_once_with(
        query=samples[0].question,
        options=options,
    )
    precision.assert_awaited_once()
    recall.assert_awaited_once()
