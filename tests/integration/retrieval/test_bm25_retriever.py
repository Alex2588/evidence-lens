from unittest.mock import patch
from uuid import UUID, uuid4, uuid5

import pytest

from evidence_lens.config import Settings
from evidence_lens.models import (
    DocumentChunk,
    PreparedDocument,
    RetrievalOptions,
)
from evidence_lens.retrieval.bm25 import BM25Retriever
from evidence_lens.retrieval.qdrant_store import QdrantStore

pytestmark = pytest.mark.integration

_EMBEDDING_DIMENSIONS = 3

_DOCUMENT_ID = UUID("12345678-1234-5678-1234-567812345678")
_ANOTHER_DOCUMENT_ID = UUID("87654321-4321-8765-4321-876543218765")
_THIRD_DOCUMENT_ID = UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")


@pytest.fixture
def documents():
    corpus = [
        (
            _DOCUMENT_ID,
            "incident.pdf",
            "incident incident incident recovery",
        ),
        (
            _ANOTHER_DOCUMENT_ID,
            "operations.pdf",
            "incident incident service policy",
        ),
        (
            _THIRD_DOCUMENT_ID,
            "support.pdf",
            "incident customer support procedure",
        ),
    ]

    return [
        PreparedDocument(
            document_id=document_id,
            content_hash=str(index + 1) * 64,
            source=source,
            chunks=[
                DocumentChunk(
                    text=text,
                    contextualized_text=f"Operations\n{text}",
                    source=source,
                    page_numbers=[1],
                    headings=["Operations"],
                    chunk_index=0,
                )
            ],
        )
        for index, (document_id, source, text) in enumerate(corpus)
    ]


@pytest.fixture
def retriever(qdrant_url, qdrant_client, documents):
    collection_name = f"test_{uuid4().hex}"

    settings = Settings(
        qdrant_url=qdrant_url,
        qdrant_collection=collection_name,
        embedding_dimensions=_EMBEDDING_DIMENSIONS,
    )

    with patch(
        "evidence_lens.retrieval.qdrant_store.get_settings",
        return_value=settings,
    ):
        qdrant_store = QdrantStore()

    try:
        qdrant_store.initialize_collection()

        for document in documents:
            qdrant_store.upsert(
                document=document,
                embeddings=[[1.0, 0.0, 0.0]],
            )

        yield BM25Retriever(qdrant_store=qdrant_store)
    finally:
        try:
            qdrant_store.close()
        finally:
            qdrant_client.delete_collection(collection_name)


def test_retrieve_returns_ranked_documents(retriever, documents):
    results = retriever.retrieve(
        query="incident",
        options=RetrievalOptions(limit=5),
    )

    assert len(results) == 3

    for result, document in zip(results, documents, strict=True):
        assert result.document_id == document.document_id
        assert result.chunk_id == uuid5(document.document_id, "0")
        assert result.chunk == document.chunks[0]

    assert results[0].score > results[1].score > results[2].score > 0


@pytest.mark.parametrize(
    ("document_ids", "expected_ids"),
    [
        (
            [_ANOTHER_DOCUMENT_ID],
            [_ANOTHER_DOCUMENT_ID],
        ),
        (
            [_THIRD_DOCUMENT_ID, _ANOTHER_DOCUMENT_ID],
            [_ANOTHER_DOCUMENT_ID, _THIRD_DOCUMENT_ID],
        ),
    ],
    ids=["single-document", "multiple-documents"],
)
def test_retrieve_respects_document_scope(retriever, document_ids, expected_ids):
    results = retriever.retrieve(
        query="incident",
        options=RetrievalOptions(
            limit=2,
            document_ids=document_ids,
        ),
    )

    assert [result.document_id for result in results] == expected_ids


def test_retrieve_returns_empty_results_for_empty_scope(retriever):
    results = retriever.retrieve(
        query="incident",
        options=RetrievalOptions(
            limit=5,
            document_ids=[],
        ),
    )

    assert results == []


def test_retrieve_respects_limit(retriever):
    results = retriever.retrieve(
        query="incident",
        options=RetrievalOptions(limit=1),
    )

    assert len(results) == 1
    assert results[0].document_id == _DOCUMENT_ID


def test_retrieve_returns_empty_results_for_unmatched_query(retriever):
    results = retriever.retrieve(
        query="cryptography",
        options=RetrievalOptions(limit=5),
    )

    assert results == []
