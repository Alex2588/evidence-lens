from evidence_lens.models import RetrievalOptions, SearchResult
from evidence_lens.retrieval.filters import build_document_filter
from evidence_lens.retrieval.qdrant_store import QdrantStore


class BM25Retriever:
    def __init__(self, qdrant_store: QdrantStore) -> None:
        self._qdrant_store = qdrant_store

    def retrieve(self, query: str, options: RetrievalOptions) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if options.document_ids == []:
            return []

        query_filter = build_document_filter(options.document_ids)
        return self._qdrant_store.search_bm25(
            query=query, limit=options.limit, query_filter=query_filter
        )
