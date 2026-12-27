from unittest.mock import Mock
from uuid import uuid4

import pytest

from evidence_lens.generation.context import ContextBuilder
from evidence_lens.generation.generator import AnswerGenerator
from evidence_lens.models import (
    AnswerResult,
    ContextPassage,
    DocumentChunk,
    GeneratedAnswer,
    RetrievalOptions,
    RetrievedContext,
    SearchResult,
)
from evidence_lens.pipeline import RAGExecutionResult, RAGPipeline
from evidence_lens.retrieval.protocols import Retriever


@pytest.fixture
def retriever():
    return Mock(spec=Retriever)


@pytest.fixture
def context_builder():
    return Mock(spec=ContextBuilder)


@pytest.fixture
def answer_generator():
    return Mock(spec=AnswerGenerator)


@pytest.fixture
def pipeline(retriever, context_builder, answer_generator):
    return RAGPipeline(
        retriever=retriever,
        context_builder=context_builder,
        answer_generator=answer_generator,
    )


@pytest.fixture
def options():
    return RetrievalOptions(
        limit=5,
        document_ids=[uuid4()],
    )


@pytest.fixture
def search_results():
    document_id = uuid4()

    texts = [
        "Document Index recovery target is 60 minutes.",
        "Document Index is owned by Search.",
        "Incident reviews must be completed within five days.",
    ]

    return [
        SearchResult(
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
        )
        for index, text in enumerate(texts)
    ]


@pytest.fixture
def context(search_results):
    return RetrievedContext(
        passages=[
            ContextPassage(
                passage_id=f"P{index + 1}",
                search_result=result,
            )
            for index, result in enumerate(search_results)
        ]
    )


def test_answer_returns_result(
    pipeline,
    retriever,
    context_builder,
    answer_generator,
    options,
    search_results,
    context,
):
    question = "What is the recovery target for Document Index?"

    retriever.retrieve.return_value = search_results
    context_builder.build.return_value = context
    answer_generator.generate.return_value = GeneratedAnswer(
        answer="The recovery target is 60 minutes.",
        passage_ids=["P1"],
        abstained=False,
    )

    result = pipeline.answer(question, options)

    assert result == AnswerResult(
        answer="The recovery target is 60 minutes.",
        citations=[context.passages[0]],
        abstained=False,
    )

    retriever.retrieve.assert_called_once_with(
        query=question,
        options=options,
    )
    context_builder.build.assert_called_once_with(
        search_results=search_results,
    )
    answer_generator.generate.assert_called_once_with(
        question=question,
        context=context,
    )


def test_answer_resolves_multiple_citations(
    pipeline,
    retriever,
    context_builder,
    answer_generator,
    options,
    search_results,
    context,
):
    retriever.retrieve.return_value = search_results
    context_builder.build.return_value = context
    answer_generator.generate.return_value = GeneratedAnswer(
        answer="Search owns Document Index. Its recovery target is 60 minutes.",
        passage_ids=["P2", "P1"],
        abstained=False,
    )

    result = pipeline.answer(
        "Who owns Document Index and what is its recovery target?",
        options,
    )

    assert result.citations == context.passages[:2]
    assert result.abstained is False


def test_answer_deduplicates_citations(
    pipeline,
    retriever,
    context_builder,
    answer_generator,
    options,
    search_results,
    context,
):
    retriever.retrieve.return_value = search_results
    context_builder.build.return_value = context
    answer_generator.generate.return_value = GeneratedAnswer(
        answer="The recovery target is 60 minutes.",
        passage_ids=["P1", "P1"],
        abstained=False,
    )

    result = pipeline.answer("What is the recovery target?", options)

    assert result.citations == [context.passages[0]]


def test_answer_abstains_when_retrieval_returns_no_results(
    pipeline,
    retriever,
    context_builder,
    answer_generator,
    options,
):
    retriever.retrieve.return_value = []
    context_builder.build.return_value = RetrievedContext(passages=[])

    result = pipeline.answer("What is the backup frequency?", options)

    assert result == AnswerResult(
        answer="The available context is insufficient to answer the question.",
        citations=[],
        abstained=True,
    )

    context_builder.build.assert_called_once_with(search_results=[])
    answer_generator.generate.assert_not_called()


def test_answer_abstains_when_no_passages_fit_context(
    pipeline,
    retriever,
    context_builder,
    answer_generator,
    options,
    search_results,
):
    retriever.retrieve.return_value = search_results
    context_builder.build.return_value = RetrievedContext(passages=[])

    result = pipeline.answer("What is the recovery target?", options)

    assert result.abstained is True
    assert result.citations == []

    context_builder.build.assert_called_once_with(
        search_results=search_results,
    )
    answer_generator.generate.assert_not_called()


def test_answer_preserves_model_abstention(
    pipeline,
    retriever,
    context_builder,
    answer_generator,
    options,
    search_results,
    context,
):
    retriever.retrieve.return_value = search_results
    context_builder.build.return_value = context
    answer_generator.generate.return_value = GeneratedAnswer(
        answer="The context does not specify the backup frequency.",
        passage_ids=[],
        abstained=True,
    )

    result = pipeline.answer("What is the backup frequency?", options)

    assert result == AnswerResult(
        answer="The context does not specify the backup frequency.",
        citations=[],
        abstained=True,
    )
    answer_generator.generate.assert_called_once()


@pytest.mark.parametrize(
    ("passage_ids", "abstained"),
    [
        (["P99"], False),
        ([], False),
        (["P1"], True),
    ],
    ids=[
        "unknown-passage",
        "missing-citations",
        "abstention-with-citations",
    ],
)
def test_answer_rejects_invalid_generated_answer(
    pipeline,
    retriever,
    context_builder,
    answer_generator,
    options,
    search_results,
    context,
    passage_ids,
    abstained,
):
    retriever.retrieve.return_value = search_results
    context_builder.build.return_value = context
    answer_generator.generate.return_value = GeneratedAnswer(
        answer="Sample answer",
        passage_ids=passage_ids,
        abstained=abstained,
    )

    with pytest.raises(ValueError):
        pipeline.answer("What is the recovery target?", options)


@pytest.mark.parametrize("question", ["", " ", "\n\t"])
def test_answer_propagates_query_validation_error(
    pipeline,
    retriever,
    context_builder,
    answer_generator,
    options,
    question,
):
    retriever.retrieve.side_effect = ValueError("Query cannot be empty")

    with pytest.raises(ValueError, match="Query cannot be empty"):
        pipeline.answer(question, options)

    context_builder.build.assert_not_called()
    answer_generator.generate.assert_not_called()


def test_answer_propagates_retrieval_error(
    pipeline,
    retriever,
    context_builder,
    answer_generator,
    options,
):
    retriever.retrieve.side_effect = RuntimeError("Retrieval failed")

    with pytest.raises(RuntimeError, match="Retrieval failed"):
        pipeline.answer("What is the recovery target?", options)

    context_builder.build.assert_not_called()
    answer_generator.generate.assert_not_called()


def test_answer_propagates_context_builder_error(
    pipeline,
    retriever,
    context_builder,
    answer_generator,
    options,
    search_results,
):
    retriever.retrieve.return_value = search_results
    context_builder.build.side_effect = RuntimeError("Context building failed")

    with pytest.raises(RuntimeError, match="Context building failed"):
        pipeline.answer("What is the recovery target?", options)

    answer_generator.generate.assert_not_called()


def test_answer_propagates_generation_error(
    pipeline,
    retriever,
    context_builder,
    answer_generator,
    options,
    search_results,
    context,
):
    retriever.retrieve.return_value = search_results
    context_builder.build.return_value = context
    answer_generator.generate.side_effect = RuntimeError("Generation failed")

    with pytest.raises(RuntimeError, match="Generation failed"):
        pipeline.answer("What is the recovery target?", options)


def test_execute_returns_answer_and_exact_generation_context(
    pipeline,
    retriever,
    context_builder,
    answer_generator,
    options,
    search_results,
    context,
):
    question = "What is the recovery target for Document Index?"

    selected_context = RetrievedContext(
        passages=context.passages[:2],
    )

    retriever.retrieve.return_value = search_results
    context_builder.build.return_value = selected_context
    answer_generator.generate.return_value = GeneratedAnswer(
        answer="The recovery target is 60 minutes.",
        passage_ids=["P1"],
        abstained=False,
    )

    execution = pipeline.execute(
        question=question,
        options=options,
    )

    assert isinstance(execution, RAGExecutionResult)

    assert execution.result == AnswerResult(
        answer="The recovery target is 60 minutes.",
        citations=[selected_context.passages[0]],
        abstained=False,
    )

    assert execution.context is selected_context
    assert len(execution.context.passages) == 2

    retriever.retrieve.assert_called_once_with(
        query=question,
        options=options,
    )
    context_builder.build.assert_called_once_with(
        search_results=search_results,
    )
    answer_generator.generate.assert_called_once_with(
        question=question,
        context=selected_context,
    )

    assert answer_generator.generate.call_args.kwargs["context"] is execution.context


@pytest.mark.parametrize(
    "has_search_results",
    [False, True],
    ids=["empty-retrieval", "no-passages-fit"],
)
def test_execute_returns_empty_context_when_abstaining(
    pipeline,
    retriever,
    context_builder,
    answer_generator,
    options,
    search_results,
    has_search_results,
):
    retrieved_results = search_results if has_search_results else []
    empty_context = RetrievedContext(passages=[])

    retriever.retrieve.return_value = retrieved_results
    context_builder.build.return_value = empty_context

    execution = pipeline.execute(
        question="What is the backup frequency?",
        options=options,
    )

    assert execution.result == AnswerResult(
        answer="The available context is insufficient to answer the question.",
        citations=[],
        abstained=True,
    )

    assert execution.context is empty_context

    context_builder.build.assert_called_once_with(
        search_results=retrieved_results,
    )
    answer_generator.generate.assert_not_called()


def test_execute_preserves_context_when_model_abstains(
    pipeline,
    retriever,
    context_builder,
    answer_generator,
    options,
    search_results,
    context,
):
    question = "What is the backup frequency?"

    retriever.retrieve.return_value = search_results
    context_builder.build.return_value = context
    answer_generator.generate.return_value = GeneratedAnswer(
        answer="The context does not specify the backup frequency.",
        passage_ids=[],
        abstained=True,
    )

    execution = pipeline.execute(
        question=question,
        options=options,
    )

    assert execution.result == AnswerResult(
        answer="The context does not specify the backup frequency.",
        citations=[],
        abstained=True,
    )

    assert execution.context is context

    answer_generator.generate.assert_called_once_with(
        question=question,
        context=context,
    )
