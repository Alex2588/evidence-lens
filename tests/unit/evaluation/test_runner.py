import asyncio
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, call, create_autospec, patch
from uuid import uuid4

import pytest
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import InstructorBaseRagasLLM

from evaluation.models import (
    EvaluationSample,
    FaithfulnessVariant,
    GenerationEvaluationResult,
    QuestionCategory,
    ReferenceEvidence,
    RetrievalEvaluationResult,
)
from evaluation.runner import (
    evaluate_generation_dataset,
    evaluate_generation_sample,
    evaluate_retrieval_dataset,
    evaluate_retrieval_sample,
)
from evidence_lens.models import (
    AnswerResult,
    ContextPassage,
    DocumentChunk,
    RetrievalOptions,
    RetrievedContext,
    SearchResult,
)
from evidence_lens.pipeline import RAGExecutionResult, RAGPipeline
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


# Generation evaluation


def make_generation_sample(
    sample_id: str = "q001",
    answerable: bool = True,
) -> EvaluationSample:
    return EvaluationSample(
        id=sample_id,
        question=f"Question {sample_id}",
        category=(QuestionCategory.FACTUAL if answerable else QuestionCategory.UNANSWERABLE),
        reference_answer="The recovery target is 60 minutes." if answerable else None,
        reference_evidence=[
            ReferenceEvidence(
                source="sample.pdf",
                page_numbers=[1],
                text="Document Index has a recovery target of 60 minutes.",
            )
        ]
        if answerable
        else [],
    )


@pytest.fixture
def generation_context():
    texts = [
        "Document Index has a recovery target of 60 minutes.",
        "Document Index is owned by Search.",
    ]

    document_id = uuid4()

    return RetrievedContext(
        passages=[
            ContextPassage(
                passage_id=f"P{index + 1}",
                search_result=SearchResult(
                    chunk_id=uuid4(),
                    document_id=document_id,
                    score=0.9 - index * 0.1,
                    chunk=DocumentChunk(
                        text=text,
                        contextualized_text=f"Operations\n{text}",
                        source="sample.pdf",
                        page_numbers=[index + 1],
                        headings=["Operations"],
                        chunk_index=index,
                    ),
                ),
            )
            for index, text in enumerate(texts)
        ]
    )


def make_execution(
    context: RetrievedContext,
    abstained: bool = False,
) -> RAGExecutionResult:
    return RAGExecutionResult(
        result=AnswerResult(
            answer=(
                "The available context is insufficient."
                if abstained
                else "The recovery target is 60 minutes."
            ),
            citations=[] if abstained else context.passages[:1],
            abstained=abstained,
        ),
        context=context,
    )


@pytest.fixture
def rag_pipeline(generation_context):
    instance = create_autospec(
        RAGPipeline,
        instance=True,
        spec_set=True,
    )

    instance.execute.return_value = make_execution(generation_context)

    return instance


@pytest.fixture
def evaluator_embeddings():
    return create_autospec(
        OpenAIEmbeddings,
        instance=True,
        spec_set=True,
    )


@pytest.fixture
def generation_metrics():
    with (
        patch(
            "evaluation.runner.calculate_faithfulness",
            autospec=True,
            return_value=0.9,
        ) as faithfulness,
        patch(
            "evaluation.runner.calculate_answer_correctness",
            autospec=True,
            return_value=0.8,
        ) as correctness,
        patch(
            "evaluation.runner.calculate_answer_relevancy",
            autospec=True,
            return_value=0.85,
        ) as relevancy,
    ):
        yield SimpleNamespace(
            faithfulness=faithfulness,
            correctness=correctness,
            relevancy=relevancy,
        )


@pytest.mark.parametrize(
    (
        "answerable",
        "abstained",
        "expected_faithfulness",
        "expected_correctness",
        "expected_relevancy",
        "expected_accuracy",
    ),
    [
        (True, False, 0.9, 0.8, 0.85, 1.0),
        (True, True, None, None, None, 0.0),
        (False, False, 0.9, None, 0.85, 0.0),
        (False, True, None, None, None, 1.0),
    ],
    ids=[
        "correct-answer-decision",
        "incorrect-abstention",
        "incorrect-answer-decision",
        "correct-abstention",
    ],
)
def test_evaluate_generation_sample_metric_eligibility(
    rag_pipeline,
    generation_context,
    options,
    evaluator_llm,
    evaluator_embeddings,
    generation_metrics,
    answerable,
    abstained,
    expected_faithfulness,
    expected_correctness,
    expected_relevancy,
    expected_accuracy,
):
    sample = make_generation_sample(answerable=answerable)
    execution = make_execution(generation_context, abstained=abstained)

    rag_pipeline.execute.return_value = execution

    result = asyncio.run(
        evaluate_generation_sample(
            sample=sample,
            rag_pipeline=rag_pipeline,
            options=options,
            evaluator_llm=evaluator_llm,
            evaluator_embeddings=evaluator_embeddings,
            faithfulness_variant=FaithfulnessVariant.STANDARD,
        )
    )

    assert isinstance(result, GenerationEvaluationResult)
    assert result.sample_id == sample.id
    assert result.category == sample.category
    assert result.answer == execution.result.answer
    assert result.answerable is answerable
    assert result.abstained is abstained
    assert result.faithfulness == expected_faithfulness
    assert result.answer_correctness == expected_correctness
    assert result.answer_relevancy == expected_relevancy
    assert result.abstention_accuracy == expected_accuracy
    assert result.rag_duration_seconds >= 0

    rag_pipeline.execute.assert_called_once_with(
        question=sample.question,
        options=options,
    )
    rag_pipeline.answer.assert_not_called()

    if abstained:
        generation_metrics.faithfulness.assert_not_awaited()
        generation_metrics.relevancy.assert_not_awaited()
    else:
        generation_metrics.faithfulness.assert_awaited_once_with(
            question=sample.question,
            answer=execution.result.answer,
            retrieved_contexts=[
                "[P1]\nOperations\nDocument Index has a recovery target of 60 minutes.",
                "[P2]\nOperations\nDocument Index is owned by Search.",
            ],
            evaluator_llm=evaluator_llm,
            variant=FaithfulnessVariant.STANDARD,
        )

        generation_metrics.relevancy.assert_awaited_once_with(
            question=sample.question,
            answer=execution.result.answer,
            evaluator_llm=evaluator_llm,
            evaluator_embeddings=evaluator_embeddings,
        )

    if answerable and not abstained:
        generation_metrics.correctness.assert_awaited_once_with(
            question=sample.question,
            answer=execution.result.answer,
            reference_answer=sample.reference_answer,
            evaluator_llm=evaluator_llm,
            evaluator_embeddings=evaluator_embeddings,
        )
    else:
        generation_metrics.correctness.assert_not_awaited()


def test_evaluate_generation_sample_handles_empty_context(
    rag_pipeline,
    options,
    evaluator_llm,
    evaluator_embeddings,
    generation_metrics,
):
    sample = make_generation_sample(answerable=False)

    rag_pipeline.execute.return_value = make_execution(
        context=RetrievedContext(passages=[]),
        abstained=True,
    )

    result = asyncio.run(
        evaluate_generation_sample(
            sample=sample,
            rag_pipeline=rag_pipeline,
            options=options,
            evaluator_llm=evaluator_llm,
            evaluator_embeddings=evaluator_embeddings,
            faithfulness_variant=FaithfulnessVariant.STANDARD,
        )
    )

    assert result.abstained is True
    assert result.abstention_accuracy == 1.0
    assert result.faithfulness is None
    assert result.answer_correctness is None
    assert result.answer_relevancy is None

    generation_metrics.faithfulness.assert_not_awaited()
    generation_metrics.correctness.assert_not_awaited()
    generation_metrics.relevancy.assert_not_awaited()


def test_evaluate_generation_sample_measures_rag_duration(
    rag_pipeline,
    options,
    evaluator_llm,
    evaluator_embeddings,
    generation_metrics,
):
    with patch("evaluation.runner.time") as clock:
        clock.perf_counter.side_effect = [10.0, 10.75]

        result = asyncio.run(
            evaluate_generation_sample(
                sample=make_generation_sample(),
                rag_pipeline=rag_pipeline,
                options=options,
                evaluator_llm=evaluator_llm,
                evaluator_embeddings=evaluator_embeddings,
                faithfulness_variant=FaithfulnessVariant.STANDARD,
            )
        )

    assert result.rag_duration_seconds == pytest.approx(0.75)
    assert clock.perf_counter.call_count == 2


def test_evaluate_generation_sample_propagates_pipeline_error(
    rag_pipeline,
    options,
    evaluator_llm,
    evaluator_embeddings,
    generation_metrics,
):
    rag_pipeline.execute.side_effect = RuntimeError("RAG execution failed")

    with pytest.raises(RuntimeError, match="RAG execution failed"):
        asyncio.run(
            evaluate_generation_sample(
                sample=make_generation_sample(),
                rag_pipeline=rag_pipeline,
                options=options,
                evaluator_llm=evaluator_llm,
                evaluator_embeddings=evaluator_embeddings,
                faithfulness_variant=FaithfulnessVariant.STANDARD,
            )
        )

    generation_metrics.faithfulness.assert_not_awaited()
    generation_metrics.correctness.assert_not_awaited()
    generation_metrics.relevancy.assert_not_awaited()


@pytest.mark.parametrize(
    "metric_name",
    [
        "faithfulness",
        "correctness",
        "relevancy",
    ],
)
def test_evaluate_generation_sample_propagates_metric_error(
    rag_pipeline,
    options,
    evaluator_llm,
    evaluator_embeddings,
    generation_metrics,
    metric_name,
):
    metric = getattr(generation_metrics, metric_name)
    metric.side_effect = RuntimeError("Generation evaluation failed")

    with pytest.raises(RuntimeError, match="Generation evaluation failed"):
        asyncio.run(
            evaluate_generation_sample(
                sample=make_generation_sample(),
                rag_pipeline=rag_pipeline,
                options=options,
                evaluator_llm=evaluator_llm,
                evaluator_embeddings=evaluator_embeddings,
                faithfulness_variant=FaithfulnessVariant.STANDARD,
            )
        )

    rag_pipeline.execute.assert_called_once()


def test_evaluate_generation_dataset_preserves_order_and_includes_all_samples(
    rag_pipeline,
    generation_context,
    options,
    evaluator_llm,
    evaluator_embeddings,
    generation_metrics,
):
    samples = [
        make_generation_sample("q003", answerable=True),
        make_generation_sample("q001", answerable=False),
        make_generation_sample("q002", answerable=True),
    ]

    rag_pipeline.execute.side_effect = [
        make_execution(generation_context),
        make_execution(generation_context, abstained=True),
        make_execution(generation_context),
    ]

    results = asyncio.run(
        evaluate_generation_dataset(
            samples=samples,
            rag_pipeline=rag_pipeline,
            options=options,
            evaluator_llm=evaluator_llm,
            evaluator_embeddings=evaluator_embeddings,
        )
    )

    assert [result.sample_id for result in results] == [
        "q003",
        "q001",
        "q002",
    ]

    assert [result.abstention_accuracy for result in results] == [
        1.0,
        1.0,
        1.0,
    ]

    assert rag_pipeline.execute.call_args_list == [
        call(question=sample.question, options=options) for sample in samples
    ]

    assert generation_metrics.faithfulness.await_count == 2
    assert generation_metrics.correctness.await_count == 2
    assert generation_metrics.relevancy.await_count == 2


def test_evaluate_generation_dataset_handles_empty_dataset(
    rag_pipeline,
    options,
    evaluator_llm,
    evaluator_embeddings,
    generation_metrics,
):
    results = asyncio.run(
        evaluate_generation_dataset(
            samples=[],
            rag_pipeline=rag_pipeline,
            options=options,
            evaluator_llm=evaluator_llm,
            evaluator_embeddings=evaluator_embeddings,
        )
    )

    assert results == []

    rag_pipeline.execute.assert_not_called()
    generation_metrics.faithfulness.assert_not_awaited()
    generation_metrics.correctness.assert_not_awaited()
    generation_metrics.relevancy.assert_not_awaited()


def test_evaluate_generation_dataset_stops_on_failure(
    rag_pipeline,
    generation_context,
    options,
    evaluator_llm,
    evaluator_embeddings,
    generation_metrics,
):
    samples = [
        make_generation_sample("q001"),
        make_generation_sample("q002"),
        make_generation_sample("q003"),
    ]

    rag_pipeline.execute.side_effect = [
        make_execution(generation_context),
        RuntimeError("RAG execution failed"),
        make_execution(generation_context),
    ]

    with pytest.raises(RuntimeError, match="RAG execution failed"):
        asyncio.run(
            evaluate_generation_dataset(
                samples=samples,
                rag_pipeline=rag_pipeline,
                options=options,
                evaluator_llm=evaluator_llm,
                evaluator_embeddings=evaluator_embeddings,
            )
        )

    assert rag_pipeline.execute.call_args_list == [
        call(question=samples[0].question, options=options),
        call(question=samples[1].question, options=options),
    ]

    generation_metrics.faithfulness.assert_awaited_once()
    generation_metrics.correctness.assert_awaited_once()
    generation_metrics.relevancy.assert_awaited_once()


def make_resume_sample(
    sample_id: str,
    answerable: bool = True,
) -> EvaluationSample:
    return EvaluationSample(
        id=sample_id,
        question=f"Question {sample_id}",
        category=(QuestionCategory.FACTUAL if answerable else QuestionCategory.UNANSWERABLE),
        reference_answer="Reference answer" if answerable else None,
        reference_evidence=(
            [
                ReferenceEvidence(
                    source="sample.pdf",
                    page_numbers=[1],
                    text="Reference evidence",
                )
            ]
            if answerable
            else []
        ),
    )


@pytest.fixture
def resume_samples():
    return [
        make_resume_sample("q001"),
        make_resume_sample("q002"),
        make_resume_sample("q003"),
    ]


@pytest.fixture(
    params=["retrieval", "generation"],
    ids=["retrieval", "generation"],
)
def resume_runner(request):
    evaluation_type = request.param
    options = RetrievalOptions(limit=5)

    if evaluation_type == "retrieval":

        def make_result(sample):
            return RetrievalEvaluationResult(
                sample_id=sample.id,
                category=sample.category,
                page_precision=0.5,
                page_recall=1.0,
                reciprocal_rank=1.0,
                retrieval_duration_seconds=0.1,
            )

        runner = partial(
            evaluate_retrieval_dataset,
            retriever=create_autospec(
                Retriever,
                instance=True,
                spec_set=True,
            ),
            options=options,
        )

    else:

        def make_result(sample):
            answerable = sample.reference_answer is not None

            return GenerationEvaluationResult(
                sample_id=sample.id,
                category=sample.category,
                answer=("Generated answer" if answerable else "Insufficient context"),
                answerable=answerable,
                abstained=not answerable,
                faithfulness=1.0 if answerable else None,
                answer_correctness=1.0 if answerable else None,
                answer_relevancy=1.0 if answerable else None,
                abstention_accuracy=1.0,
                rag_duration_seconds=0.1,
            )

        runner = partial(
            evaluate_generation_dataset,
            rag_pipeline=create_autospec(
                RAGPipeline,
                instance=True,
                spec_set=True,
            ),
            options=options,
            evaluator_llm=create_autospec(
                InstructorBaseRagasLLM,
                instance=True,
                spec_set=True,
            ),
            evaluator_embeddings=create_autospec(
                OpenAIEmbeddings,
                instance=True,
                spec_set=True,
            ),
        )

    def evaluate_sample(sample, **kwargs):
        return make_result(sample)

    with patch(
        f"evaluation.runner.evaluate_{evaluation_type}_sample",
        autospec=True,
        side_effect=evaluate_sample,
    ) as evaluator:
        yield runner, evaluator, make_result


def test_resume_dataset_skips_completed_samples(
    resume_runner,
    resume_samples,
):
    runner, evaluator, make_result = resume_runner

    completed = [
        make_result(resume_samples[2]),
        make_result(resume_samples[0]),
    ]

    original_completed = completed.copy()

    results = asyncio.run(
        runner(
            samples=resume_samples,
            completed_results=completed,
        )
    )

    assert [result.sample_id for result in results] == [
        "q001",
        "q002",
        "q003",
    ]

    assert results[0] is completed[1]
    assert results[2] is completed[0]

    assert evaluator.await_count == 1
    assert evaluator.await_args.args[0] == resume_samples[1]

    assert completed == original_completed


def test_resume_dataset_handles_complete_checkpoint(
    resume_runner,
    resume_samples,
):
    runner, evaluator, make_result = resume_runner
    on_progress = Mock()

    completed = [make_result(sample) for sample in reversed(resume_samples)]

    results = asyncio.run(
        runner(
            samples=resume_samples,
            completed_results=completed,
            on_progress=on_progress,
        )
    )

    assert [result.sample_id for result in results] == [
        "q001",
        "q002",
        "q003",
    ]

    evaluator.assert_not_awaited()
    on_progress.assert_not_called()


def test_resume_dataset_reports_incremental_progress(
    resume_runner,
    resume_samples,
):
    runner, evaluator, _ = resume_runner
    on_progress = Mock()

    results = asyncio.run(
        runner(
            samples=resume_samples,
            on_progress=on_progress,
        )
    )

    snapshots = [invocation.args[0] for invocation in on_progress.call_args_list]

    assert snapshots == [
        results[:1],
        results[:2],
        results[:3],
    ]

    assert evaluator.await_count == 3
    assert on_progress.call_count == 3

    assert len({id(snapshot) for snapshot in snapshots}) == 3


def test_resume_dataset_progress_includes_restored_results(
    resume_runner,
    resume_samples,
):
    runner, evaluator, make_result = resume_runner
    on_progress = Mock()

    completed = [make_result(resume_samples[2])]

    results = asyncio.run(
        runner(
            samples=resume_samples,
            completed_results=completed,
            on_progress=on_progress,
        )
    )

    assert on_progress.call_args_list == [
        call([results[0], results[2]]),
        call(results),
    ]

    assert evaluator.await_count == 2


def test_resume_dataset_rejects_duplicate_completed_results(
    resume_runner,
    resume_samples,
):
    runner, evaluator, make_result = resume_runner
    on_progress = Mock()

    result = make_result(resume_samples[0])

    with pytest.raises(ValueError, match="Duplicate completed result"):
        asyncio.run(
            runner(
                samples=resume_samples,
                completed_results=[result, result],
                on_progress=on_progress,
            )
        )

    evaluator.assert_not_awaited()
    on_progress.assert_not_called()


def test_resume_dataset_rejects_unknown_completed_result(
    resume_runner,
    resume_samples,
):
    runner, evaluator, make_result = resume_runner

    unknown = make_result(make_resume_sample("unknown-sample"))

    with pytest.raises(ValueError, match="does not belong"):
        asyncio.run(
            runner(
                samples=resume_samples,
                completed_results=[unknown],
            )
        )

    evaluator.assert_not_awaited()


def test_resume_dataset_rejects_unexpected_evaluation_result(
    resume_runner,
    resume_samples,
):
    runner, evaluator, make_result = resume_runner
    on_progress = Mock()

    evaluator.side_effect = None
    evaluator.return_value = make_result(resume_samples[1])

    with pytest.raises(ValueError, match="Expected result for sample_id"):
        asyncio.run(
            runner(
                samples=resume_samples,
                on_progress=on_progress,
            )
        )

    assert evaluator.await_count == 1
    on_progress.assert_not_called()


def test_resume_dataset_stops_on_evaluation_failure(
    resume_runner,
    resume_samples,
):
    runner, evaluator, make_result = resume_runner
    on_progress = Mock()

    first_result = make_result(resume_samples[0])

    evaluator.side_effect = [
        first_result,
        RuntimeError("Evaluation failed"),
    ]

    with pytest.raises(RuntimeError, match="Evaluation failed"):
        asyncio.run(
            runner(
                samples=resume_samples,
                on_progress=on_progress,
            )
        )

    assert evaluator.await_count == 2
    on_progress.assert_called_once_with([first_result])


def test_resume_dataset_stops_on_progress_callback_failure(
    resume_runner,
    resume_samples,
):
    runner, evaluator, _ = resume_runner

    on_progress = Mock(
        side_effect=OSError("Checkpoint write failed"),
    )

    with pytest.raises(OSError, match="Checkpoint write failed"):
        asyncio.run(
            runner(
                samples=resume_samples,
                on_progress=on_progress,
            )
        )

    assert evaluator.await_count == 1
    assert on_progress.call_count == 1


def test_resume_dataset_handles_empty_dataset(
    resume_runner,
):
    runner, evaluator, _ = resume_runner
    on_progress = Mock()

    results = asyncio.run(
        runner(
            samples=[],
            completed_results=[],
            on_progress=on_progress,
        )
    )

    assert results == []

    evaluator.assert_not_awaited()
    on_progress.assert_not_called()


def test_resume_dataset_callback_cannot_modify_accumulated_list(
    resume_runner,
    resume_samples,
):
    runner, evaluator, _ = resume_runner

    def clear_snapshot(results):
        results.clear()

    results = asyncio.run(
        runner(
            samples=resume_samples,
            on_progress=clear_snapshot,
        )
    )

    assert [result.sample_id for result in results] == [
        "q001",
        "q002",
        "q003",
    ]

    assert evaluator.await_count == 3


@pytest.mark.parametrize(
    "variant",
    [
        FaithfulnessVariant.STANDARD,
        FaithfulnessVariant.QUESTION_AWARE,
    ],
)
def test_evaluate_generation_dataset_forwards_faithfulness_variant(
    rag_pipeline,
    options,
    evaluator_llm,
    evaluator_embeddings,
    generation_metrics,
    variant,
):
    samples = [
        make_generation_sample("q001"),
        make_generation_sample("q002"),
    ]

    asyncio.run(
        evaluate_generation_dataset(
            samples=samples,
            rag_pipeline=rag_pipeline,
            options=options,
            evaluator_llm=evaluator_llm,
            evaluator_embeddings=evaluator_embeddings,
            faithfulness_variant=variant,
        )
    )

    calls = generation_metrics.faithfulness.await_args_list

    assert len(calls) == len(samples)
    assert all(item.kwargs["variant"] is variant for item in calls)
