from unittest.mock import create_autospec
from uuid import UUID

import pytest
from qdrant_client import models

from evidence_lens.models import DocumentChunk, RetrievalOptions, SearchResult
from evidence_lens.retrieval.bm25 import BM25Retriever
from evidence_lens.retrieval.qdrant_store import QdrantStore

_DOCUMENT_ID = UUID("12345678-1234-5678-1234-567812345678")
_ANOTHER_DOCUMENT_ID = UUID("87654321-4321-8765-4321-876543218765")


@pytest.fixture
def retriever():
    qdrant_store = create_autospec(
        QdrantStore,
        instance=True,
        spec_set=True,
    )

    return BM25Retriever(qdrant_store=qdrant_store), qdrant_store


@pytest.fixture
def search_results():
    return [
        SearchResult(
            chunk_id=UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"),
            document_id=_DOCUMENT_ID,
            score=1.75,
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


def test_retrieve_returns_search_results(retriever, search_results):
    instance, qdrant_store = retriever
    qdrant_store.search_bm25.return_value = search_results

    results = instance.retrieve(
        query="Incident policy",
        options=RetrievalOptions(limit=5),
    )

    assert results == search_results

    qdrant_store.search_bm25.assert_called_once_with(
        query="Incident policy",
        limit=5,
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
    instance, qdrant_store = retriever
    qdrant_store.search_bm25.return_value = []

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

    qdrant_store.search_bm25.assert_called_once_with(
        query="Incident policy",
        limit=5,
        query_filter=expected_filter,
    )


def test_retrieve_short_circuits_empty_document_scope(retriever):
    instance, qdrant_store = retriever

    results = instance.retrieve(
        query="Incident policy",
        options=RetrievalOptions(
            limit=5,
            document_ids=[],
        ),
    )

    assert results == []
    qdrant_store.search_bm25.assert_not_called()


@pytest.mark.parametrize("query", ["", "   ", "\t\n"])
@pytest.mark.parametrize("document_ids", [None, []])
def test_retrieve_rejects_blank_query(retriever, query, document_ids):
    instance, qdrant_store = retriever

    with pytest.raises(ValueError, match="Query cannot be empty"):
        instance.retrieve(
            query=query,
            options=RetrievalOptions(
                limit=5,
                document_ids=document_ids,
            ),
        )

    qdrant_store.search_bm25.assert_not_called()


def test_retrieve_returns_empty_results(retriever):
    instance, qdrant_store = retriever
    qdrant_store.search_bm25.return_value = []

    results = instance.retrieve(
        query="Unknown terminology",
        options=RetrievalOptions(limit=5),
    )

    assert results == []
    qdrant_store.search_bm25.assert_called_once()


def test_retrieve_propagates_store_error(retriever):
    instance, qdrant_store = retriever
    qdrant_store.search_bm25.side_effect = RuntimeError("Qdrant unavailable")

    with pytest.raises(RuntimeError, match="Qdrant unavailable"):
        instance.retrieve(
            query="Incident policy",
            options=RetrievalOptions(limit=5),
        )
