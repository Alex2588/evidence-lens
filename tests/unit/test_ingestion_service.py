from pathlib import Path
from unittest.mock import Mock, call, create_autospec
from uuid import UUID

import pytest

from evidence_lens.ingestion.preparation.pipeline import (
    DocumentPreparationPipeline,
)
from evidence_lens.ingestion.service import DocumentIngestionService
from evidence_lens.models import (
    DocumentChunk,
    DocumentIngestionResult,
    PreparedDocument,
)
from evidence_lens.retrieval.embeddings import EmbeddingService
from evidence_lens.retrieval.vectorstore import QdrantVectorStore


@pytest.fixture
def service():
    preparation_pipeline = create_autospec(
        DocumentPreparationPipeline,
        instance=True,
        spec_set=True,
    )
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

    instance = DocumentIngestionService(
        preparation_pipeline=preparation_pipeline,
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    return instance, preparation_pipeline, embedding_service, vector_store


@pytest.fixture
def document():
    return PreparedDocument(
        document_id=UUID("12345678-1234-5678-1234-567812345678"),
        content_hash="a" * 64,
        source="sample.pdf",
        chunks=[
            DocumentChunk(
                text=f"Sample text {index}",
                contextualized_text=f"Purpose\nSample text {index}",
                source="sample.pdf",
                page_numbers=[index + 1],
                headings=["Purpose"],
                chunk_index=index,
            )
            for index in range(2)
        ],
    )


def test_ingest_returns_result(service, document):
    instance, preparation, embedding, vector_store = service
    file_path = Path("sample.pdf")
    embeddings = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

    preparation.prepare.return_value = document
    embedding.embed_documents.return_value = embeddings

    result = instance.ingest(file_path)

    assert result == DocumentIngestionResult(
        document_id=document.document_id,
        source=document.source,
        chunk_count=2,
    )

    preparation.prepare.assert_called_once_with(file_path=file_path)

    embedding.embed_documents.assert_called_once_with(
        [chunk.contextualized_text for chunk in document.chunks]
    )

    vector_store.upsert.assert_called_once_with(
        document=document,
        embeddings=embeddings,
    )


def test_ingest_skips_empty_document(service, document):
    instance, preparation, embedding, vector_store = service
    empty_document = document.model_copy(update={"chunks": []})

    preparation.prepare.return_value = empty_document

    result = instance.ingest(Path("sample.pdf"))

    assert result == DocumentIngestionResult(
        document_id=empty_document.document_id,
        source=empty_document.source,
        chunk_count=0,
    )

    embedding.embed_documents.assert_not_called()
    vector_store.upsert.assert_not_called()


def test_ingest_propagates_preparation_error(service):
    instance, preparation, embedding, vector_store = service

    preparation.prepare.side_effect = ValueError("Invalid document")

    with pytest.raises(ValueError, match="Invalid document"):
        instance.ingest(Path("sample.pdf"))

    embedding.embed_documents.assert_not_called()
    vector_store.upsert.assert_not_called()


def test_ingest_propagates_embedding_error(service, document):
    instance, preparation, embedding, vector_store = service

    preparation.prepare.return_value = document
    embedding.embed_documents.side_effect = RuntimeError("Embedding service unavailable")

    with pytest.raises(RuntimeError, match="Embedding service unavailable"):
        instance.ingest(Path("sample.pdf"))

    vector_store.upsert.assert_not_called()


def test_ingest_propagates_persistence_error(service, document):
    instance, preparation, embedding, vector_store = service

    preparation.prepare.return_value = document
    embedding.embed_documents.return_value = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
    vector_store.upsert.side_effect = RuntimeError("Qdrant unavailable")

    with pytest.raises(RuntimeError, match="Qdrant unavailable"):
        instance.ingest(Path("sample.pdf"))

    vector_store.upsert.assert_called_once()


def test_ingest_executes_dependencies_in_order(service, document):
    instance, preparation, embedding, vector_store = service
    file_path = Path("sample.pdf")
    texts = [chunk.contextualized_text for chunk in document.chunks]
    embeddings = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

    preparation.prepare.return_value = document
    embedding.embed_documents.return_value = embeddings

    manager = Mock()
    manager.attach_mock(preparation, "preparation")
    manager.attach_mock(embedding, "embedding")
    manager.attach_mock(vector_store, "vector_store")

    instance.ingest(file_path)

    assert manager.mock_calls == [
        call.preparation.prepare(file_path=file_path),
        call.embedding.embed_documents(texts),
        call.vector_store.upsert(
            document=document,
            embeddings=embeddings,
        ),
    ]
