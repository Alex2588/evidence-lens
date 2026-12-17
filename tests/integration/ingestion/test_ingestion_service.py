from contextlib import ExitStack
from unittest.mock import create_autospec, patch
from uuid import uuid4, uuid5

import pytest

from evidence_lens.ingestion.preparation.cache import DocumentCache
from evidence_lens.ingestion.preparation.chunker import DocumentChunker
from evidence_lens.ingestion.preparation.parser import DocumentParser
from evidence_lens.ingestion.preparation.pipeline import DocumentPreparationPipeline
from evidence_lens.ingestion.service import DocumentIngestionService
from evidence_lens.retrieval.embeddings import EmbeddingService
from evidence_lens.retrieval.qdrant_store import QdrantStore

pytestmark = pytest.mark.integration

_EMBEDDING_DIMENSIONS = 3
_TOKENIZER_NAME = "Qwen/Qwen3-Embedding-4B"
_MAX_TOKENS = 512


@pytest.fixture
def ingestion_service(tmp_path, qdrant_url, qdrant_client):
    collection_name = f"test_{uuid4().hex}"

    with ExitStack() as stack:
        cache = DocumentCache(
            cache_dir=tmp_path / "cache",
            expire_days=7,
        )
        stack.callback(cache.close)

        parser = DocumentParser()
        chunker = DocumentChunker(
            tokenizer_name=_TOKENIZER_NAME,
            max_tokens=_MAX_TOKENS,
        )

        preparation_pipeline = DocumentPreparationPipeline(
            parser=parser,
            chunker=chunker,
            cache=cache,
        )

        qdrant_store = QdrantStore(
            url=qdrant_url,
            collection_name=collection_name,
            embedding_dimensions=_EMBEDDING_DIMENSIONS,
        )

        stack.callback(qdrant_client.delete_collection, collection_name)
        stack.callback(qdrant_store.close)

        qdrant_store.initialize_collection()

        embedding_service = create_autospec(
            EmbeddingService,
            instance=True,
            spec_set=True,
        )
        embedding_service.embed_documents.side_effect = lambda texts: [
            [1.0, 0.0, 0.0] for _ in texts
        ]

        service = DocumentIngestionService(
            preparation_pipeline=preparation_pipeline,
            embedding_service=embedding_service,
            qdrant_store=qdrant_store,
        )

        yield service, collection_name, embedding_service


def test_ingest_persists_document(ingestion_service, qdrant_client, sample_pdf):
    service, collection_name, embedding_service = ingestion_service

    result = service.ingest(sample_pdf)

    assert result.source == sample_pdf.name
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

        assert payload is not None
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


def test_ingest_is_idempotent(ingestion_service, qdrant_client, sample_pdf):
    service, collection_name, embedding_service = ingestion_service

    first_result = service.ingest(sample_pdf)

    with patch(
        "evidence_lens.ingestion.preparation.parser.DocumentParser.parse",
        autospec=True,
    ) as parse:
        second_result = service.ingest(sample_pdf)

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
