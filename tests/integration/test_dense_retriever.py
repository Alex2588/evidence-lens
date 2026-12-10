from unittest.mock import create_autospec, patch
from uuid import UUID, uuid4

import pytest

from evidence_lens.config import Settings
from evidence_lens.models import (
    DocumentChunk,
    PreparedDocument,
    RetrievalOptions,
)
from evidence_lens.retrieval.dense import DenseRetriever
from evidence_lens.retrieval.embeddings import EmbeddingService
from evidence_lens.retrieval.vectorstore import QdrantVectorStore

pytestmark = pytest.mark.integration

_EMBEDDING_DIMENSIONS = 3

_DOCUMENT_IDS = [
    UUID("12345678-1234-5678-1234-567812345678"),
    UUID("87654321-4321-8765-4321-876543218765"),
    UUID("11111111-2222-3333-4444-555555555555"),
]


@pytest.fixture
def retriever(qdrant_url, qdrant_client):
    collection_name = f"test_{uuid4().hex}"

    settings = Settings(
        qdrant_url=qdrant_url,
        qdrant_collection=collection_name,
        embedding_dimensions=_EMBEDDING_DIMENSIONS,
    )

    with patch(
        "evidence_lens.retrieval.vectorstore.get_settings",
        return_value=settings,
    ):
        vector_store = QdrantVectorStore()

    embedding_service = create_autospec(
        EmbeddingService,
        instance=True,
        spec_set=True,
    )
    embedding_service.embed_query.return_value = [1.0, 0.0, 0.0]

    try:
        vector_store.initialize_collection()

        instance = DenseRetriever(
            embedding_service=embedding_service,
            vector_store=vector_store,
        )

        yield instance, vector_store

    finally:
        try:
            vector_store.close()
        finally:
            qdrant_client.delete_collection(collection_name)


@pytest.fixture
def indexed_retriever(retriever):
    instance, vector_store = retriever

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.8, 0.6, 0.0],
        [0.6, 0.8, 0.0],
    ]

    for index, (document_id, embedding) in enumerate(zip(_DOCUMENT_IDS, embeddings, strict=True)):
        source = f"document_{index}.pdf"

        document = PreparedDocument(
            document_id=document_id,
            content_hash=str(index) * 64,
            source=source,
            chunks=[
                DocumentChunk(
                    text=f"Document content {index}",
                    contextualized_text=f"Introduction\nDocument content {index}",
                    source=source,
                    page_numbers=[1],
                    headings=["Introduction"],
                    chunk_index=0,
                )
            ],
        )

        vector_store.upsert(
            document=document,
            embeddings=[embedding],
        )

    return instance


def test_retrieve_returns_ranked_documents(indexed_retriever):
    results = indexed_retriever.retrieve(
        query="Document content",
        options=RetrievalOptions(limit=3),
    )

    assert [result.document_id for result in results] == _DOCUMENT_IDS

    assert [result.score for result in results] == pytest.approx([1.0, 0.8, 0.6])


@pytest.mark.parametrize(
    ("document_ids", "expected_ids"),
    [
        (
            [_DOCUMENT_IDS[1]],
            [_DOCUMENT_IDS[1]],
        ),
        (
            [_DOCUMENT_IDS[2], _DOCUMENT_IDS[1]],
            [_DOCUMENT_IDS[1], _DOCUMENT_IDS[2]],
        ),
    ],
)
def test_retrieve_respects_document_scope(indexed_retriever, document_ids, expected_ids):
    results = indexed_retriever.retrieve(
        query="Document content",
        options=RetrievalOptions(
            limit=2,
            document_ids=document_ids,
        ),
    )

    assert [result.document_id for result in results] == expected_ids


def test_retrieve_returns_no_matching_documents(indexed_retriever):
    results = indexed_retriever.retrieve(
        query="Document content",
        options=RetrievalOptions(
            limit=5,
            document_ids=[UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")],
        ),
    )

    assert results == []


def test_retrieve_respects_limit(indexed_retriever):
    results = indexed_retriever.retrieve(
        query="Document content",
        options=RetrievalOptions(limit=2),
    )

    assert [result.document_id for result in results] == _DOCUMENT_IDS[:2]
