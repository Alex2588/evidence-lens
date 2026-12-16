import pytest

from evidence_lens.generation.citations import resolve_citations
from evidence_lens.models import RetrievedContext


def test_resolve_citations_resolves_single_reference(retrieved_context):
    citations = resolve_citations(
        passage_ids=["P1"],
        context=retrieved_context,
    )

    assert citations == [retrieved_context.passages[0]]


def test_resolve_citations_resolves_multiple_references(retrieved_context):
    citations = resolve_citations(
        passage_ids=["P1", "P3"],
        context=retrieved_context,
    )

    assert citations == [
        retrieved_context.passages[0],
        retrieved_context.passages[2],
    ]


def test_resolve_citations_preserves_context_order(retrieved_context):
    citations = resolve_citations(
        passage_ids=["P3", "P1", "P2"],
        context=retrieved_context,
    )

    assert [citation.passage_id for citation in citations] == [
        "P1",
        "P2",
        "P3",
    ]


def test_resolve_citations_deduplicates_references(retrieved_context):
    citations = resolve_citations(
        passage_ids=["P3", "P1", "P3", "P1"],
        context=retrieved_context,
    )

    assert [citation.passage_id for citation in citations] == [
        "P1",
        "P3",
    ]


def test_resolve_citations_returns_original_passage_objects(
    retrieved_context,
):
    citations = resolve_citations(
        passage_ids=["P1", "P3"],
        context=retrieved_context,
    )

    assert citations[0] is retrieved_context.passages[0]
    assert citations[1] is retrieved_context.passages[2]


def test_resolve_citations_returns_empty_list_for_empty_references(
    retrieved_context,
):
    citations = resolve_citations(
        passage_ids=[],
        context=retrieved_context,
    )

    assert citations == []


def test_resolve_citations_handles_empty_context_and_references():
    citations = resolve_citations(
        passage_ids=[],
        context=RetrievedContext(passages=[]),
    )

    assert citations == []


def test_resolve_citations_rejects_unknown_reference(retrieved_context):
    with pytest.raises(
        ValueError,
        match=r"Unknown passage references: \['P99'\]",
    ):
        resolve_citations(
            passage_ids=["P99"],
            context=retrieved_context,
        )


def test_resolve_citations_rejects_mixed_known_and_unknown_references(
    retrieved_context,
):
    with pytest.raises(
        ValueError,
        match=r"Unknown passage references: \['P99'\]",
    ):
        resolve_citations(
            passage_ids=["P1", "P99"],
            context=retrieved_context,
        )


def test_resolve_citations_reports_unique_sorted_unknown_references(
    retrieved_context,
):
    with pytest.raises(
        ValueError,
        match=r"Unknown passage references: \['P4', 'P99'\]",
    ):
        resolve_citations(
            passage_ids=["P99", "P4", "P99", "P1"],
            context=retrieved_context,
        )


def test_resolve_citations_rejects_reference_to_empty_context():
    with pytest.raises(
        ValueError,
        match=r"Unknown passage references: \['P1'\]",
    ):
        resolve_citations(
            passage_ids=["P1"],
            context=RetrievedContext(passages=[]),
        )


def test_resolve_citations_does_not_modify_inputs(retrieved_context):
    passage_ids = ["P3", "P1", "P3"]

    original_ids = passage_ids.copy()
    original_context = retrieved_context.model_copy(deep=True)

    resolve_citations(
        passage_ids=passage_ids,
        context=retrieved_context,
    )

    assert passage_ids == original_ids
    assert retrieved_context == original_context
