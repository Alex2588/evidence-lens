from unittest.mock import create_autospec
from uuid import UUID

import pytest
from qdrant_client import models

from evidence_lens.models import DocumentChunk, RetrievalOptions, SearchResult
from evidence_lens.retrieval.dense import DenseRetriever
from evidence_lens.retrieval.embeddings import EmbeddingService
from evidence_lens.retrieval.vectorstore import QdrantVectorStore


@pytest.fixture
def retriever():
    embedding_service = create_autospec(
        EmbeddingService,
        instance=True,
        spec_set=True,
    )
    vector_store = create_autospec(
        QdrantVectorStore,
        instance=True,
        spec_set=True,
    )

    instance = DenseRetriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    return instance, embedding_service, vector_store


@pytest.fixture
def search_result():
    return SearchResult(
        chunk_id=UUID("12345678-1234-5678-1234-567812345678"),
        document_id=UUID("87654321-4321-8765-4321-876543218765"),
        chunk=DocumentChunk(
            text="Production incidents must be recorded.",
            contextualized_text=("Incident policy\nProduction incidents must be recorded."),
            source="sample.pdf",
            page_numbers=[1],
            headings=["Incident policy"],
            chunk_index=0,
        ),
        score=0.95,
    )


def test_retrieve_returns_search_results(retriever, search_result):
    instance, embedding_service, vector_store = retriever

    query = "How should incidents be recorded?"
    query_embedding = [1.0, 0.0, 0.0]
    options = RetrievalOptions(limit=5)

    embedding_service.embed_query.return_value = query_embedding
    vector_store.search.return_value = [search_result]

    results = instance.retrieve(query, options)

    assert results == [search_result]

    embedding_service.embed_query.assert_called_once_with(query=query)

    vector_store.search.assert_called_once_with(
        query_embedding=query_embedding,
        limit=5,
        query_filter=None,
    )


@pytest.mark.parametrize(
    "document_ids",
    [
        [UUID("12345678-1234-5678-1234-567812345678")],
        [
            UUID("12345678-1234-5678-1234-567812345678"),
            UUID("87654321-4321-8765-4321-876543218765"),
        ],
    ],
)
def test_retrieve_builds_document_filter(retriever, document_ids):
    instance, embedding_service, vector_store = retriever

    query_embedding = [1.0, 0.0, 0.0]
    embedding_service.embed_query.return_value = query_embedding
    vector_store.search.return_value = []

    options = RetrievalOptions(
        limit=5,
        document_ids=document_ids,
    )

    instance.retrieve("Incident policy", options)

    expected_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchAny(
                    any=[str(document_id) for document_id in document_ids],
                ),
            )
        ]
    )

    vector_store.search.assert_called_once_with(
        query_embedding=query_embedding,
        limit=5,
        query_filter=expected_filter,
    )


def test_retrieve_skips_empty_document_scope(retriever):
    instance, embedding_service, vector_store = retriever

    options = RetrievalOptions(
        limit=5,
        document_ids=[],
    )

    assert instance.retrieve("Incident policy", options) == []

    embedding_service.embed_query.assert_not_called()
    vector_store.search.assert_not_called()


@pytest.mark.parametrize("query", ["", "   ", "\t\n"])
@pytest.mark.parametrize("document_ids", [None, []])
def test_retrieve_rejects_blank_query(retriever, query, document_ids):
    instance, embedding_service, vector_store = retriever

    options = RetrievalOptions(
        limit=5,
        document_ids=document_ids,
    )

    with pytest.raises(ValueError, match="Query cannot be empty"):
        instance.retrieve(query, options)

    embedding_service.embed_query.assert_not_called()
    vector_store.search.assert_not_called()


def test_retrieve_returns_empty_results(retriever):
    instance, embedding_service, vector_store = retriever

    embedding_service.embed_query.return_value = [1.0, 0.0, 0.0]
    vector_store.search.return_value = []

    results = instance.retrieve(
        "Unknown topic",
        RetrievalOptions(limit=5),
    )

    assert results == []


def test_retrieve_propagates_embedding_error(retriever):
    instance, embedding_service, vector_store = retriever

    embedding_service.embed_query.side_effect = RuntimeError("Embedding service unavailable")

    with pytest.raises(RuntimeError, match="Embedding service unavailable"):
        instance.retrieve(
            "Incident policy",
            RetrievalOptions(limit=5),
        )

    vector_store.search.assert_not_called()


def test_retrieve_propagates_vector_store_error(retriever):
    instance, embedding_service, vector_store = retriever

    embedding_service.embed_query.return_value = [1.0, 0.0, 0.0]
    vector_store.search.side_effect = RuntimeError("Qdrant unavailable")

    with pytest.raises(RuntimeError, match="Qdrant unavailable"):
        instance.retrieve(
            "Incident policy",
            RetrievalOptions(limit=5),
        )
