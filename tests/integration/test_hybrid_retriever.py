from unittest.mock import create_autospec, patch
from uuid import UUID, uuid4, uuid5

import pytest

from evidence_lens.config import Settings
from evidence_lens.models import (
    DocumentChunk,
    PreparedDocument,
    RetrievalOptions,
)
from evidence_lens.retrieval.embeddings import EmbeddingService
from evidence_lens.retrieval.hybrid import HybridRetriever
from evidence_lens.retrieval.qdrant_store import QdrantStore

pytestmark = pytest.mark.integration

_EMBEDDING_DIMENSIONS = 3
_PREFETCH_LIMIT = 2

_DOCUMENT_A_ID = UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
_DOCUMENT_B_ID = UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
_DOCUMENT_C_ID = UUID("cccccccc-cccc-cccc-cccc-cccccccccccc")
_DOCUMENT_D_ID = UUID("dddddddd-dddd-dddd-dddd-dddddddddddd")

_QUERY_EMBEDDING = [1.0, 0.0, 0.0]


@pytest.fixture
def documents():
    corpus = [
        (
            _DOCUMENT_A_ID,
            "service.pdf",
            "service outage recovery procedure",
        ),
        (
            _DOCUMENT_B_ID,
            "recovery.pdf",
            "incident incident recovery procedure",
        ),
        (
            _DOCUMENT_C_ID,
            "incident.pdf",
            "incident incident incident procedure",
        ),
        (
            _DOCUMENT_D_ID,
            "database.pdf",
            "database backup retention policy",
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

    embedding_service = create_autospec(
        EmbeddingService,
        instance=True,
        spec_set=True,
    )
    embedding_service.embed_query.return_value = _QUERY_EMBEDDING

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.8, 0.6, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
    ]

    try:
        qdrant_store.initialize_collection()

        for document, embedding in zip(documents, embeddings, strict=True):
            qdrant_store.upsert(
                document=document,
                embeddings=[embedding],
            )

        instance = HybridRetriever(
            embedding_service=embedding_service,
            qdrant_store=qdrant_store,
            prefetch_limit=_PREFETCH_LIMIT,
        )

        yield instance, embedding_service

    finally:
        try:
            qdrant_store.close()
        finally:
            qdrant_client.delete_collection(collection_name)


def test_retrieve_returns_fused_results(retriever, documents):
    instance, embedding_service = retriever

    results = instance.retrieve(
        query="incident",
        options=RetrievalOptions(limit=2),
    )

    assert len(results) == 2

    assert results[0].document_id == _DOCUMENT_B_ID
    assert results[0].chunk == documents[1].chunks[0]
    assert results[0].chunk_id == uuid5(_DOCUMENT_B_ID, "0")

    assert results[1].document_id in {
        _DOCUMENT_A_ID,
        _DOCUMENT_C_ID,
    }

    assert results[0].score > results[1].score > 0

    embedding_service.embed_query.assert_called_once_with(
        query="incident",
    )


@pytest.mark.parametrize(
    ("document_ids", "expected_ids"),
    [
        (
            [_DOCUMENT_D_ID],
            [_DOCUMENT_D_ID],
        ),
        (
            [_DOCUMENT_B_ID, _DOCUMENT_C_ID],
            [_DOCUMENT_C_ID, _DOCUMENT_B_ID],
        ),
    ],
    ids=["single-document", "multiple-documents"],
)
def test_retrieve_respects_document_scope(retriever, document_ids, expected_ids):
    instance, _ = retriever

    results = instance.retrieve(
        query="incident",
        options=RetrievalOptions(
            limit=2,
            document_ids=document_ids,
        ),
    )

    assert len(results) == len(expected_ids)
    assert {result.document_id for result in results} == set(expected_ids)


def test_retrieve_returns_empty_results_for_empty_scope(retriever):
    instance, embedding_service = retriever

    results = instance.retrieve(
        query="incident",
        options=RetrievalOptions(
            limit=5,
            document_ids=[],
        ),
    )

    assert results == []
    embedding_service.embed_query.assert_not_called()


def test_retrieve_respects_limit(retriever):
    instance, _ = retriever

    results = instance.retrieve(
        query="incident",
        options=RetrievalOptions(limit=1),
    )

    assert len(results) == 1
    assert results[0].document_id == _DOCUMENT_B_ID


def test_retrieve_expands_prefetch_limit_when_required(retriever):
    instance, _ = retriever

    results = instance.retrieve(
        query="incident",
        options=RetrievalOptions(limit=4),
    )

    assert len(results) == 4

    assert {result.document_id for result in results} == {
        _DOCUMENT_A_ID,
        _DOCUMENT_B_ID,
        _DOCUMENT_C_ID,
        _DOCUMENT_D_ID,
    }

    assert len({result.chunk_id for result in results}) == 4


def test_retrieve_returns_dense_candidates_without_lexical_matches(
    retriever,
):
    instance, embedding_service = retriever

    results = instance.retrieve(
        query="cryptography",
        options=RetrievalOptions(limit=2),
    )

    assert len(results) == 2

    assert [result.document_id for result in results] == [
        _DOCUMENT_A_ID,
        _DOCUMENT_B_ID,
    ]

    embedding_service.embed_query.assert_called_once_with(
        query="cryptography",
    )
