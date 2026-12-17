from unittest.mock import call, create_autospec
from uuid import uuid4

import pytest

from evidence_lens.generation.context import (
    ContextBuilder,
    format_context,
    format_passage,
)
from evidence_lens.generation.tokenizer import TokenCounter
from evidence_lens.models import (
    ContextPassage,
    DocumentChunk,
    RetrievedContext,
    SearchResult,
)

_MAX_TOKENS = 100


def make_search_result(
    text: str,
    score: float = 0.8,
    chunk_index: int = 0,
) -> SearchResult:
    return SearchResult(
        chunk_id=uuid4(),
        document_id=uuid4(),
        score=score,
        chunk=DocumentChunk(
            text=text,
            contextualized_text=f"Recovery targets\n{text}",
            source="sample.pdf",
            page_numbers=[1],
            headings=["Recovery targets"],
            chunk_index=chunk_index,
        ),
    )


@pytest.fixture
def token_counter():
    return create_autospec(
        TokenCounter,
        instance=True,
        spec_set=True,
    )


@pytest.fixture
def builder(token_counter):
    return ContextBuilder(
        token_counter=token_counter,
        max_tokens=_MAX_TOKENS,
    )


@pytest.mark.parametrize("max_tokens", [0, -1, -100])
def test_context_builder_rejects_invalid_token_budget(token_counter, max_tokens):
    with pytest.raises(ValueError, match="Context token budget must be at least 1"):
        ContextBuilder(
            token_counter=token_counter,
            max_tokens=max_tokens,
        )

    token_counter.count_text.assert_not_called()


def test_build_returns_empty_context_for_empty_results(builder, token_counter):
    context = builder.build([])

    assert context.passages == []
    token_counter.count_text.assert_not_called()


def test_build_includes_all_passages_within_budget(builder, token_counter):
    results = [
        make_search_result("First passage", score=0.9),
        make_search_result("Second passage", score=0.8),
        make_search_result("Third passage", score=0.7),
    ]

    token_counter.count_text.side_effect = [20, 40, 60]

    context = builder.build(results)

    assert [p.passage_id for p in context.passages] == [
        "P1",
        "P2",
        "P3",
    ]
    assert [p.search_result for p in context.passages] == results
    assert token_counter.count_text.call_count == 3


def test_build_preserves_input_order(builder, token_counter):
    results = [
        make_search_result("First passage", score=0.4),
        make_search_result("Second passage", score=0.9),
        make_search_result("Third passage", score=0.6),
    ]

    token_counter.count_text.return_value = 50

    context = builder.build(results)

    assert [p.search_result for p in context.passages] == results


def test_build_accepts_exact_token_budget(builder, token_counter):
    result = make_search_result("Recovery target")

    token_counter.count_text.return_value = 100

    context = builder.build([result])

    assert len(context.passages) == 1
    assert context.passages[0].search_result == result


def test_build_skips_oversized_passages_and_continues(builder, token_counter):
    results = [
        make_search_result("First passage"),
        make_search_result("Oversized passage"),
        make_search_result("Third passage"),
        make_search_result("Fourth passage"),
    ]

    token_counter.count_text.side_effect = [40, 120, 70, 90]

    context = builder.build(results)

    assert [p.passage_id for p in context.passages] == [
        "P1",
        "P2",
        "P3",
    ]
    assert [p.search_result for p in context.passages] == [
        results[0],
        results[2],
        results[3],
    ]
    assert token_counter.count_text.call_count == 4


def test_build_skips_oversized_first_passage(builder, token_counter):
    results = [
        make_search_result("Oversized passage"),
        make_search_result("Smaller passage"),
    ]

    token_counter.count_text.side_effect = [101, 50]

    context = builder.build(results)

    assert len(context.passages) == 1
    assert context.passages[0].passage_id == "P1"
    assert context.passages[0].search_result == results[1]


def test_build_returns_empty_context_when_no_passage_fits(builder, token_counter):
    results = [
        make_search_result("First passage"),
        make_search_result("Second passage"),
    ]

    token_counter.count_text.return_value = 101

    context = builder.build(results)

    assert context.passages == []
    assert token_counter.count_text.call_count == 2


def test_build_counts_complete_formatted_context(builder, token_counter):
    results = [
        make_search_result("First passage"),
        make_search_result("Second passage"),
    ]

    token_counter.count_text.return_value = 50

    context = builder.build(results)

    expected_first = "[P1]\nRecovery targets\nFirst passage"
    expected_complete = (
        "[P1]\nRecovery targets\nFirst passage\n\n[P2]\nRecovery targets\nSecond passage"
    )

    assert token_counter.count_text.call_args_list == [
        call(expected_first),
        call(expected_complete),
    ]

    assert format_context(context) == expected_complete


def test_build_excludes_rejected_passages_from_token_counting(builder, token_counter):
    results = [
        make_search_result("Accepted passage"),
        make_search_result("Rejected passage"),
        make_search_result("Next passage"),
    ]

    token_counter.count_text.side_effect = [40, 120, 80]

    builder.build(results)

    expected_context = (
        "[P1]\nRecovery targets\nAccepted passage\n\n[P2]\nRecovery targets\nNext passage"
    )

    token_counter.count_text.assert_called_with(expected_context)


def test_build_propagates_token_counter_error(builder, token_counter):
    result = make_search_result("Recovery target")

    token_counter.count_text.side_effect = RuntimeError("Tokenization failed")

    with pytest.raises(RuntimeError, match="Tokenization failed"):
        builder.build([result])


def test_format_passage_uses_contextualized_text():
    result = make_search_result("Document Index recovery target is 60 minutes.")

    passage = ContextPassage(
        passage_id="P1",
        search_result=result,
    )

    assert format_passage(passage) == (
        "[P1]\nRecovery targets\nDocument Index recovery target is 60 minutes."
    )


def test_format_context_joins_passages():
    context = RetrievedContext(
        passages=[
            ContextPassage(
                passage_id="P1",
                search_result=make_search_result("First passage"),
            ),
            ContextPassage(
                passage_id="P2",
                search_result=make_search_result("Second passage"),
            ),
        ]
    )

    assert format_context(context) == (
        "[P1]\nRecovery targets\nFirst passage\n\n[P2]\nRecovery targets\nSecond passage"
    )


def test_format_context_returns_empty_string_for_empty_context():
    assert format_context(RetrievedContext(passages=[])) == ""
