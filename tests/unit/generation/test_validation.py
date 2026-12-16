import pytest

from evidence_lens.generation.validation import validate_answer
from evidence_lens.models import GeneratedAnswer, RetrievedContext


def test_validate_answer_accepts_valid_answer(retrieved_context):
    answer = GeneratedAnswer(
        answer="The recovery target is 60 minutes.",
        passage_ids=["P1"],
        abstained=False,
    )

    assert validate_answer(answer, retrieved_context) is None


def test_validate_answer_accepts_multiple_passage_references(
    retrieved_context,
):
    answer = GeneratedAnswer(
        answer="Search owns Document Index and its recovery target is 60 minutes.",
        passage_ids=["P1", "P2"],
        abstained=False,
    )

    assert validate_answer(answer, retrieved_context) is None


@pytest.mark.parametrize(
    "context",
    [
        pytest.param("populated", id="populated-context"),
        pytest.param("empty", id="empty-context"),
    ],
)
def test_validate_answer_accepts_abstention(retrieved_context, context):
    answer = GeneratedAnswer(
        answer="The supplied context is insufficient.",
        passage_ids=[],
        abstained=True,
    )

    selected_context = (
        retrieved_context if context == "populated" else RetrievedContext(passages=[])
    )

    assert validate_answer(answer, selected_context) is None


@pytest.mark.parametrize("text", [" ", "\n", "\t", " \n\t "])
def test_validate_answer_rejects_blank_answer(retrieved_context, text):
    answer = GeneratedAnswer(
        answer=text,
        passage_ids=["P1"],
        abstained=False,
    )

    with pytest.raises(
        ValueError,
        match="Generated answer cannot be empty",
    ):
        validate_answer(answer, retrieved_context)


def test_validate_answer_rejects_abstention_with_passage_references(
    retrieved_context,
):
    answer = GeneratedAnswer(
        answer="The supplied context is insufficient.",
        passage_ids=["P1"],
        abstained=True,
    )

    with pytest.raises(
        ValueError,
        match="Abstained answer cannot contain passage references",
    ):
        validate_answer(answer, retrieved_context)


def test_validate_answer_rejects_answer_without_passage_references(
    retrieved_context,
):
    answer = GeneratedAnswer(
        answer="The recovery target is 60 minutes.",
        passage_ids=[],
        abstained=False,
    )

    with pytest.raises(
        ValueError,
        match="Non-abstained answer must contain passage references",
    ):
        validate_answer(answer, retrieved_context)


@pytest.mark.parametrize("passage_id", ["P99", "P0", "E1", "p1", ""])
def test_validate_answer_rejects_unknown_passage_reference(retrieved_context, passage_id):
    answer = GeneratedAnswer(
        answer="The recovery target is 60 minutes.",
        passage_ids=[passage_id],
        abstained=False,
    )

    with pytest.raises(
        ValueError,
        match=f"Passage {passage_id} is not present in the supplied context",
    ):
        validate_answer(answer, retrieved_context)


def test_validate_answer_rejects_mixed_known_and_unknown_references(
    retrieved_context,
):
    answer = GeneratedAnswer(
        answer="The recovery target is 60 minutes.",
        passage_ids=["P1", "P99"],
        abstained=False,
    )

    with pytest.raises(
        ValueError,
        match="Passage P99 is not present in the supplied context",
    ):
        validate_answer(answer, retrieved_context)


def test_validate_answer_rejects_reference_to_empty_context():
    answer = GeneratedAnswer(
        answer="The recovery target is 60 minutes.",
        passage_ids=["P1"],
        abstained=False,
    )

    with pytest.raises(
        ValueError,
        match="Passage P1 is not present in the supplied context",
    ):
        validate_answer(answer, RetrievedContext(passages=[]))


def test_validate_answer_accepts_duplicate_references(retrieved_context):
    answer = GeneratedAnswer(
        answer="The recovery target is 60 minutes.",
        passage_ids=["P1", "P1"],
        abstained=False,
    )

    assert validate_answer(answer, retrieved_context) is None


def test_validate_answer_does_not_modify_inputs(retrieved_context):
    answer = GeneratedAnswer(
        answer=" The recovery target is 60 minutes. ",
        passage_ids=["P2", "P1", "P2"],
        abstained=False,
    )

    original_answer = answer.model_copy(deep=True)
    original_context = retrieved_context.model_copy(deep=True)

    validate_answer(answer, retrieved_context)

    assert answer == original_answer
    assert retrieved_context == original_context
