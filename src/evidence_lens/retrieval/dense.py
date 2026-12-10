from uuid import UUID

from qdrant_client import models

from evidence_lens.models import RetrievalOptions, SearchResult
from evidence_lens.retrieval.embeddings import EmbeddingService
from evidence_lens.retrieval.vectorstore import QdrantVectorStore


class DenseRetriever:
    def __init__(
        self, embedding_service: EmbeddingService, vector_store: QdrantVectorStore
    ) -> None:
        self._embedding_service = embedding_service
        self._vector_store = vector_store

    def retrieve(self, query: str, options: RetrievalOptions) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if options.document_ids == []:
            return []

        query_embedding = self._embedding_service.embed_query(query=query)
        query_filter = self._build_query_filter(options.document_ids)

        return self._vector_store.search(
            query_embedding=query_embedding, limit=options.limit, query_filter=query_filter
        )

    @staticmethod
    def _build_query_filter(document_ids: list[UUID] | None) -> models.Filter | None:
        if document_ids is None:
            return None

        return models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchAny(
                        any=[str(document_id) for document_id in document_ids],
                    ),
                )
            ]
        )
