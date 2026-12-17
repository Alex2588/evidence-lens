from evidence_lens.generation.tokenizer import TokenCounter
from evidence_lens.models import ContextPassage, RetrievedContext, SearchResult


class ContextBuilder:
    def __init__(
        self,
        token_counter: TokenCounter,
        *,
        max_tokens: int,
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("Context token budget must be at least 1")

        self._token_counter = token_counter
        self._context_max_tokens = max_tokens

    def build(
        self,
        search_results: list[SearchResult],
    ) -> RetrievedContext:
        passages: list[ContextPassage] = []

        for search_result in search_results:
            context_passage = ContextPassage(
                passage_id=f"P{len(passages) + 1}",
                search_result=search_result,
            )

            candidate_context = RetrievedContext(passages=[*passages, context_passage])
            token_count = self._token_counter.count_text(format_context(candidate_context))

            if token_count > self._context_max_tokens:
                continue

            passages.append(context_passage)

        return RetrievedContext(passages=passages)


def format_passage(passage: ContextPassage) -> str:
    return f"[{passage.passage_id}]\n{passage.search_result.chunk.contextualized_text}"


def format_context(context: RetrievedContext) -> str:
    return "\n\n".join(format_passage(passage) for passage in context.passages)
