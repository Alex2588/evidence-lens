from unittest.mock import patch
from uuid import UUID, uuid4, uuid5

import pytest
from qdrant_client import QdrantClient, models
from testcontainers.core.container import DockerContainer
from testcontainers.core.wait_strategies import HttpWaitStrategy

from evidence_lens.config import Settings
from evidence_lens.models import DocumentChunk, ProcessedDocument
from evidence_lens.retrieval.vectorstore import QdrantVectorStore

pytestmark = pytest.mark.integration

_QDRANT_IMAGE = "qdrant/qdrant:v1.20.1"
_QDRANT_PORT = 6333
_EMBEDDING_DIMENSIONS = 3


@pytest.fixture(scope="session")
def qdrant_url():
    container = (
        DockerContainer(_QDRANT_IMAGE)
        .with_exposed_ports(_QDRANT_PORT)
        .waiting_for(HttpWaitStrategy(_QDRANT_PORT).for_status_code(200))
    )

    with container:
        host = container.get_container_host_ip()
        port = container.get_exposed_port(_QDRANT_PORT)

        yield f"http://{host}:{port}"


@pytest.fixture(scope="session")
def qdrant_client(qdrant_url):
    client = QdrantClient(url=qdrant_url)

    try:
        yield client
    finally:
        client.close()


@pytest.fixture
def store(qdrant_url, qdrant_client):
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
        instance = QdrantVectorStore()

    try:
        instance.initialize_collection()
        yield instance, collection_name
    finally:
        try:
            instance.close()
        finally:
            qdrant_client.delete_collection(collection_name)


def test_initialize_creates_collection_with_expected_schema(store, qdrant_client):
    _, collection_name = store

    collection = qdrant_client.get_collection(collection_name)
    vectors_config = collection.config.params.vectors

    assert isinstance(vectors_config, models.VectorParams)
    assert vectors_config.size == _EMBEDDING_DIMENSIONS
    assert vectors_config.distance == models.Distance.COSINE

    assert collection.payload_schema["document_id"].data_type == models.PayloadSchemaType.UUID
    assert collection.payload_schema["source"].data_type == models.PayloadSchemaType.KEYWORD


@pytest.fixture
def document():
    return ProcessedDocument(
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


def test_upsert_persists_points(store, qdrant_client, document):
    instance, collection_name = store
    embeddings = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

    instance.upsert(document, embeddings)

    point_ids = [
        str(uuid5(document.document_id, str(chunk.chunk_index))) for chunk in document.chunks
    ]

    points = qdrant_client.retrieve(
        collection_name=collection_name,
        ids=point_ids,
        with_payload=True,
        with_vectors=True,
    )

    assert len(points) == len(document.chunks)

    points_by_id = {point.id: point for point in points}

    for chunk, embedding, point_id in zip(document.chunks, embeddings, point_ids, strict=True):
        point = points_by_id[point_id]

        assert point.payload == {
            **chunk.model_dump(mode="json"),
            "document_id": str(document.document_id),
        }
        assert point.vector == pytest.approx(embedding)


def test_upsert_is_idempotent(store, qdrant_client, document):
    instance, collection_name = store
    embeddings = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

    instance.upsert(document, embeddings)
    instance.upsert(document, embeddings)

    result = qdrant_client.count(
        collection_name=collection_name,
        exact=True,
    )

    assert result.count == len(document.chunks)


def test_upsert_updates_existing_points(store, qdrant_client, document):
    instance, collection_name = store

    instance.upsert(
        document,
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )

    updated_embeddings = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]

    instance.upsert(document, updated_embeddings)

    point_id = str(uuid5(document.document_id, "0"))

    points = qdrant_client.retrieve(
        collection_name=collection_name,
        ids=[point_id],
        with_vectors=True,
    )

    assert len(points) == 1
    assert points[0].vector == pytest.approx(updated_embeddings[0])

    assert qdrant_client.count(
        collection_name=collection_name,
        exact=True,
    ).count == len(document.chunks)


def test_initialize_preserves_existing_data(store, qdrant_client, document):
    instance, collection_name = store

    instance.upsert(
        document,
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )

    instance.initialize_collection()

    result = qdrant_client.count(
        collection_name=collection_name,
        exact=True,
    )

    assert result.count == len(document.chunks)


def test_search_returns_ranked_results(store, document):
    instance, _ = store

    instance.upsert(
        document,
        [[1.0, 0.0, 0.0], [0.6, 0.8, 0.0]],
    )

    results = instance.search(
        query_embedding=[1.0, 0.0, 0.0],
        limit=2,
    )

    assert len(results) == 2

    for result, chunk, expected_score in zip(results, document.chunks, [1.0, 0.6], strict=True):
        assert result.chunk_id == uuid5(document.document_id, str(chunk.chunk_index))
        assert result.document_id == document.document_id
        assert result.chunk == chunk
        assert result.score == pytest.approx(expected_score)


def test_search_respects_limit(store, document):
    instance, _ = store

    instance.upsert(
        document,
        [[1.0, 0.0, 0.0], [0.6, 0.8, 0.0]],
    )

    results = instance.search(
        query_embedding=[1.0, 0.0, 0.0],
        limit=1,
    )

    assert len(results) == 1
    assert results[0].chunk == document.chunks[0]


@pytest.fixture
def another_document():
    return ProcessedDocument(
        document_id=UUID("87654321-4321-8765-4321-876543218765"),
        content_hash="b" * 64,
        source="another.pdf",
        chunks=[
            DocumentChunk(
                text="Another document",
                contextualized_text="Introduction\nAnother document",
                source="another.pdf",
                page_numbers=[1],
                headings=["Introduction"],
                chunk_index=0,
            )
        ],
    )


@pytest.mark.parametrize("field_name", ["document_id", "source"])
def test_search_filters_by_metadata(store, document, another_document, field_name):
    instance, _ = store

    instance.upsert(
        document,
        [[0.6, 0.8, 0.0], [0.0, 1.0, 0.0]],
    )
    instance.upsert(
        another_document,
        [[1.0, 0.0, 0.0]],
    )

    field_value = str(document.document_id) if field_name == "document_id" else document.source

    query_filter = models.Filter(
        must=[
            models.FieldCondition(
                key=field_name,
                match=models.MatchValue(value=field_value),
            )
        ]
    )

    results = instance.search(
        query_embedding=[1.0, 0.0, 0.0],
        limit=2,
        query_filter=query_filter,
    )

    assert len(results) == 2
    assert all(result.document_id == document.document_id for result in results)
    assert [result.chunk for result in results] == document.chunks


@pytest.mark.parametrize(
    ("score_threshold", "expected_count"),
    [
        (0.5, 2),
        (0.7, 1),
        (0.95, 0),
    ],
)
def test_search_respects_score_threshold(store, document, score_threshold, expected_count):
    instance, _ = store

    instance.upsert(
        document,
        [[0.8, 0.6, 0.0], [0.6, 0.8, 0.0]],
    )

    results = instance.search(
        query_embedding=[1.0, 0.0, 0.0],
        limit=5,
        score_threshold=score_threshold,
    )

    assert len(results) == expected_count
    assert all(result.score >= score_threshold for result in results)
    assert [result.chunk for result in results] == (document.chunks[:expected_count])


def test_search_returns_empty_results_for_empty_collection(store):
    instance, _ = store

    results = instance.search(
        query_embedding=[1.0, 0.0, 0.0],
        limit=5,
    )

    assert results == []
