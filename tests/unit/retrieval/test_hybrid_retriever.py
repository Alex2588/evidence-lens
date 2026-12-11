from unittest.mock import Mock, create_autospec
from uuid import UUID

import pytest
from qdrant_client import models

from evidence_lens.models import DocumentChunk, RetrievalOptions, SearchResult
from evidence_lens.retrieval.embeddings import EmbeddingService
from evidence_lens.retrieval.hybrid import HybridRetriever
from evidence_lens.retrieval.qdrant_store import QdrantStore

_DOCUMENT_ID = UUID("12345678-1234-5678-1234-567812345678")
_ANOTHER_DOCUMENT_ID = UUID("87654321-4321-8765-4321-876543218765")

_PREFETCH_LIMIT = 20
_QUERY_EMBEDDING = [0.1, 0.2, 0.3]


@pytest.fixture
def retriever():
    embedding_service = create_autospec(
        EmbeddingService,
        instance=True,
        spec_set=True,
    )
    qdrant_store = create_autospec(
        QdrantStore,
        instance=True,
        spec_set=True,
    )

    embedding_service.embed_query.return_value = _QUERY_EMBEDDING
    qdrant_store.search_hybrid.return_value = []

    instance = HybridRetriever(
        embedding_service=embedding_service,
        qdrant_store=qdrant_store,
        prefetch_limit=_PREFETCH_LIMIT,
    )

    return instance, embedding_service, qdrant_store


@pytest.fixture
def search_results():
    return [
        SearchResult(
            chunk_id=UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"),
            document_id=_DOCUMENT_ID,
            score=0.75,
            chunk=DocumentChunk(
                text="Incident recovery policy",
                contextualized_text="Operations\nIncident recovery policy",
                source="operations.pdf",
                page_numbers=[1],
                headings=["Operations"],
                chunk_index=0,
            ),
        )
    ]


@pytest.mark.parametrize("prefetch_limit", [0, -1])
def test_constructor_rejects_invalid_prefetch_limit(prefetch_limit):
    embedding_service = create_autospec(
        EmbeddingService,
        instance=True,
        spec_set=True,
    )
    qdrant_store = create_autospec(
        QdrantStore,
        instance=True,
        spec_set=True,
    )

    with pytest.raises(ValueError, match="Prefetch limit must be at least 1"):
        HybridRetriever(
            embedding_service=embedding_service,
            qdrant_store=qdrant_store,
            prefetch_limit=prefetch_limit,
        )


def test_retrieve_returns_search_results(retriever, search_results):
    instance, embedding_service, qdrant_store = retriever
    qdrant_store.search_hybrid.return_value = search_results

    results = instance.retrieve(
        query="Incident policy",
        options=RetrievalOptions(limit=5),
    )

    assert results == search_results

    embedding_service.embed_query.assert_called_once_with(
        query="Incident policy",
    )

    qdrant_store.search_hybrid.assert_called_once_with(
        query="Incident policy",
        query_embedding=_QUERY_EMBEDDING,
        limit=5,
        prefetch_limit=20,
        query_filter=None,
    )


@pytest.mark.parametrize(
    ("limit", "expected_prefetch_limit"),
    [
        (5, 20),
        (20, 20),
        (30, 30),
    ],
    ids=["below-configured", "equal-to-configured", "above-configured"],
)
def test_retrieve_resolves_effective_prefetch_limit(retriever, limit, expected_prefetch_limit):
    instance, _, qdrant_store = retriever

    instance.retrieve(
        query="Incident policy",
        options=RetrievalOptions(limit=limit),
    )

    qdrant_store.search_hybrid.assert_called_once_with(
        query="Incident policy",
        query_embedding=_QUERY_EMBEDDING,
        limit=limit,
        prefetch_limit=expected_prefetch_limit,
        query_filter=None,
    )


@pytest.mark.parametrize(
    "document_ids",
    [
        [_DOCUMENT_ID],
        [_DOCUMENT_ID, _ANOTHER_DOCUMENT_ID],
    ],
    ids=["single-document", "multiple-documents"],
)
def test_retrieve_respects_document_scope(retriever, document_ids):
    instance, embedding_service, qdrant_store = retriever

    instance.retrieve(
        query="Incident policy",
        options=RetrievalOptions(
            limit=5,
            document_ids=document_ids,
        ),
    )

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

    embedding_service.embed_query.assert_called_once_with(
        query="Incident policy",
    )

    qdrant_store.search_hybrid.assert_called_once_with(
        query="Incident policy",
        query_embedding=_QUERY_EMBEDDING,
        limit=5,
        prefetch_limit=20,
        query_filter=expected_filter,
    )


def test_retrieve_short_circuits_empty_document_scope(retriever):
    instance, embedding_service, qdrant_store = retriever

    results = instance.retrieve(
        query="Incident policy",
        options=RetrievalOptions(
            limit=5,
            document_ids=[],
        ),
    )

    assert results == []

    embedding_service.embed_query.assert_not_called()
    qdrant_store.search_hybrid.assert_not_called()


@pytest.mark.parametrize("query", ["", "   ", "\t\n"])
@pytest.mark.parametrize("document_ids", [None, []])
def test_retrieve_rejects_blank_query(retriever, query, document_ids):
    instance, embedding_service, qdrant_store = retriever

    with pytest.raises(ValueError, match="Query cannot be empty"):
        instance.retrieve(
            query=query,
            options=RetrievalOptions(
                limit=5,
                document_ids=document_ids,
            ),
        )

    embedding_service.embed_query.assert_not_called()
    qdrant_store.search_hybrid.assert_not_called()


def test_retrieve_generates_embedding_before_search(retriever):
    instance, embedding_service, qdrant_store = retriever

    manager = Mock()
    manager.attach_mock(embedding_service.embed_query, "embed_query")
    manager.attach_mock(qdrant_store.search_hybrid, "search_hybrid")

    instance.retrieve(
        query="Incident policy",
        options=RetrievalOptions(limit=5),
    )

    assert [entry[0] for entry in manager.mock_calls] == [
        "embed_query",
        "search_hybrid",
    ]


def test_retrieve_returns_empty_results(retriever):
    instance, embedding_service, qdrant_store = retriever

    results = instance.retrieve(
        query="Unknown terminology",
        options=RetrievalOptions(limit=5),
    )

    assert results == []

    embedding_service.embed_query.assert_called_once()
    qdrant_store.search_hybrid.assert_called_once()


def test_retrieve_propagates_embedding_error(retriever):
    instance, embedding_service, qdrant_store = retriever

    embedding_service.embed_query.side_effect = RuntimeError("Embedding service unavailable")

    with pytest.raises(RuntimeError, match="Embedding service unavailable"):
        instance.retrieve(
            query="Incident policy",
            options=RetrievalOptions(limit=5),
        )

    qdrant_store.search_hybrid.assert_not_called()


def test_retrieve_propagates_store_error(retriever):
    instance, embedding_service, qdrant_store = retriever

    qdrant_store.search_hybrid.side_effect = RuntimeError("Qdrant unavailable")

    with pytest.raises(RuntimeError, match="Qdrant unavailable"):
        instance.retrieve(
            query="Incident policy",
            options=RetrievalOptions(limit=5),
        )

    embedding_service.embed_query.assert_called_once()
    qdrant_store.search_hybrid.assert_called_once()
