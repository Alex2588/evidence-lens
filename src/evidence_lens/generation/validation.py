from evidence_lens.models import GeneratedAnswer, RetrievedContext


def validate_answer(generated_answer: GeneratedAnswer, context: RetrievedContext) -> None:
    if not generated_answer.answer.strip():
        raise ValueError("Generated answer cannot be empty")

    if generated_answer.abstained and generated_answer.passage_ids:
        raise ValueError("Abstained answer cannot contain passage references")

    if not generated_answer.abstained and not generated_answer.passage_ids:
        raise ValueError("Non-abstained answer must contain passage references")

    context_passage_ids = {passage.passage_id for passage in context.passages}

    for passage_id in generated_answer.passage_ids:
        if passage_id not in context_passage_ids:
            raise ValueError(f"Passage {passage_id} is not present in the supplied context")
