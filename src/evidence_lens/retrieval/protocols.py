from typing import Protocol

from evidence_lens.models import RetrievalOptions, SearchResult


class Retriever(Protocol):
    """Common contract for document retrieval strategies."""

    def retrieve(self, query: str, options: RetrievalOptions) -> list[SearchResult]:
        """Retrieve relevant document chunks.

        Results must be ordered by decreasing relevance,
        respect document filters, and not exceed the requested limit.

        Return an empty list when no matching chunks exist.
        Raise ValueError for blank queries.
        Propagate operational failures.
        """
        ...
