from evidence_lens.models import RetrievalOptions, SearchResult
from evidence_lens.retrieval.embeddings import EmbeddingService
from evidence_lens.retrieval.filters import build_document_filter
from evidence_lens.retrieval.qdrant_store import QdrantStore


class DenseRetriever:
    def __init__(self, embedding_service: EmbeddingService, qdrant_store: QdrantStore) -> None:
        self._embedding_service = embedding_service
        self._qdrant_store = qdrant_store

    def retrieve(self, query: str, options: RetrievalOptions) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if options.document_ids == []:
            return []

        query_embedding = self._embedding_service.embed_query(query=query)
        query_filter = build_document_filter(options.document_ids)

        return self._qdrant_store.search_dense(
            query_embedding=query_embedding, limit=options.limit, query_filter=query_filter
        )
