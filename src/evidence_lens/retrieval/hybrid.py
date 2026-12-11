from evidence_lens.models import RetrievalOptions, SearchResult
from evidence_lens.retrieval.embeddings import EmbeddingService
from evidence_lens.retrieval.filters import build_document_filter
from evidence_lens.retrieval.qdrant_store import QdrantStore


class HybridRetriever:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        qdrant_store: QdrantStore,
        prefetch_limit: int,
    ) -> None:
        if prefetch_limit <= 0:
            raise ValueError("Prefetch limit must be at least 1")

        self._embedding_service = embedding_service
        self._qdrant_store = qdrant_store
        self._prefetch_limit = prefetch_limit

    def retrieve(
        self,
        query: str,
        options: RetrievalOptions,
    ) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if options.document_ids == []:
            return []

        prefetch_limit = max(self._prefetch_limit, options.limit)
        query_embedding = self._embedding_service.embed_query(query=query)
        query_filter = build_document_filter(options.document_ids)

        return self._qdrant_store.search_hybrid(
            query=query,
            query_embedding=query_embedding,
            limit=options.limit,
            prefetch_limit=prefetch_limit,
            query_filter=query_filter,
        )
