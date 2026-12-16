from evidence_lens.models import ContextPassage, RetrievedContext


def resolve_citations(
    passage_ids: list[str],
    context: RetrievedContext,
) -> list[ContextPassage]:
    requested_ids = set(passage_ids)
    context_passage_ids = {passage.passage_id for passage in context.passages}

    unknown_ids = requested_ids - context_passage_ids

    if unknown_ids:
        raise ValueError(f"Unknown passage references: {sorted(unknown_ids)}")

    return [passage for passage in context.passages if passage.passage_id in requested_ids]
