from pathlib import Path
from unittest.mock import create_autospec, patch
from uuid import uuid4, uuid5

import pytest

from evidence_lens.config import Settings
from evidence_lens.ingestion.preparation.pipeline import (
    DocumentPreparationPipeline,
)
from evidence_lens.ingestion.service import DocumentIngestionService
from evidence_lens.retrieval.embeddings import EmbeddingService
from evidence_lens.retrieval.vectorstore import QdrantVectorStore

pytestmark = pytest.mark.integration

_EMBEDDING_DIMENSIONS = 3
_SAMPLE_PDF = Path(__file__).resolve().parents[1] / "fixtures" / "sample.pdf"


@pytest.fixture
def ingestion_service(tmp_path, qdrant_url, qdrant_client):
    collection_name = f"test_{uuid4().hex}"

    settings = Settings(
        cache_dir=tmp_path / "cache",
        qdrant_url=qdrant_url,
        qdrant_collection=collection_name,
        embedding_dimensions=_EMBEDDING_DIMENSIONS,
    )

    with (
        patch(
            "evidence_lens.ingestion.preparation.cache.get_settings",
            return_value=settings,
        ),
        patch(
            "evidence_lens.ingestion.preparation.chunker.get_settings",
            return_value=settings,
        ),
        patch(
            "evidence_lens.retrieval.vectorstore.get_settings",
            return_value=settings,
        ),
    ):
        preparation_pipeline = DocumentPreparationPipeline()
        vector_store = QdrantVectorStore()

        embedding_service = create_autospec(
            EmbeddingService,
            instance=True,
            spec_set=True,
        )
        embedding_service.embed_documents.side_effect = lambda texts: [
            [1.0, 0.0, 0.0] for _ in texts
        ]

        try:
            vector_store.initialize_collection()

            service = DocumentIngestionService(
                preparation_pipeline=preparation_pipeline,
                embedding_service=embedding_service,
                vector_store=vector_store,
            )

            yield service, collection_name, embedding_service
        finally:
            try:
                preparation_pipeline.close()
            finally:
                try:
                    vector_store.close()
                finally:
                    qdrant_client.delete_collection(collection_name)


def test_ingest_persists_document(ingestion_service, qdrant_client):
    service, collection_name, embedding_service = ingestion_service

    result = service.ingest(_SAMPLE_PDF)

    assert result.source == _SAMPLE_PDF.name
    assert result.chunk_count > 0

    assert (
        qdrant_client.count(
            collection_name=collection_name,
            exact=True,
        ).count
        == result.chunk_count
    )

    points, next_offset = qdrant_client.scroll(
        collection_name=collection_name,
        limit=result.chunk_count,
        with_payload=True,
        with_vectors=False,
    )

    assert next_offset is None
    assert len(points) == result.chunk_count

    points = sorted(
        points,
        key=lambda point: point.payload["chunk_index"],
    )

    for index, point in enumerate(points):
        payload = point.payload

        assert payload["document_id"] == str(result.document_id)
        assert payload["source"] == result.source
        assert payload["chunk_index"] == index
        assert payload["text"].strip()
        assert payload["contextualized_text"].strip()
        assert payload["page_numbers"]

        assert point.id == str(uuid5(result.document_id, str(index)))

    embedding_service.embed_documents.assert_called_once_with(
        [point.payload["contextualized_text"] for point in points]
    )


def test_ingest_is_idempotent(ingestion_service, qdrant_client):
    service, collection_name, embedding_service = ingestion_service

    first_result = service.ingest(_SAMPLE_PDF)

    with patch(
        "evidence_lens.ingestion.preparation.parser.DocumentParser.parse",
        autospec=True,
    ) as parse:
        second_result = service.ingest(_SAMPLE_PDF)

        parse.assert_not_called()

    assert first_result.chunk_count > 0
    assert first_result == second_result

    assert (
        qdrant_client.count(
            collection_name=collection_name,
            exact=True,
        ).count
        == first_result.chunk_count
    )

    assert embedding_service.embed_documents.call_count == 2
