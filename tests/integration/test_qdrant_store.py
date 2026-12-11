from unittest.mock import patch
from uuid import UUID, uuid4, uuid5

import pytest
from qdrant_client import models

from evidence_lens.config import Settings
from evidence_lens.models import DocumentChunk, PreparedDocument
from evidence_lens.retrieval.qdrant_store import QdrantStore

pytestmark = pytest.mark.integration


_EMBEDDING_DIMENSIONS = 3


@pytest.fixture
def store(qdrant_url, qdrant_client):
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
        instance = QdrantStore()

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

    text_index = collection.payload_schema["contextualized_text"]

    assert text_index.data_type == models.PayloadSchemaType.TEXT
    assert isinstance(text_index.params, models.TextIndexParams)
    assert text_index.params.tokenizer == models.TokenizerType.WORD
    assert text_index.params.lowercase is True

    assert isinstance(
        text_index.params.scoring,
        models.TextScoringParams,
    )
    assert text_index.params.scoring.type == models.TextScoringType.BM25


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


def test_search_dense_returns_ranked_results(store, document):
    instance, _ = store

    instance.upsert(
        document,
        [[1.0, 0.0, 0.0], [0.6, 0.8, 0.0]],
    )

    results = instance.search_dense(
        query_embedding=[1.0, 0.0, 0.0],
        limit=2,
    )

    assert len(results) == 2

    for result, chunk, expected_score in zip(results, document.chunks, [1.0, 0.6], strict=True):
        assert result.chunk_id == uuid5(document.document_id, str(chunk.chunk_index))
        assert result.document_id == document.document_id
        assert result.chunk == chunk
        assert result.score == pytest.approx(expected_score)


def test_search_dense_respects_limit(store, document):
    instance, _ = store

    instance.upsert(
        document,
        [[1.0, 0.0, 0.0], [0.6, 0.8, 0.0]],
    )

    results = instance.search_dense(
        query_embedding=[1.0, 0.0, 0.0],
        limit=1,
    )

    assert len(results) == 1
    assert results[0].chunk == document.chunks[0]


@pytest.fixture
def another_document():
    return PreparedDocument(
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
def test_search_dense_filters_by_metadata(store, document, another_document, field_name):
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

    results = instance.search_dense(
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
def test_search_dense_respects_score_threshold(store, document, score_threshold, expected_count):
    instance, _ = store

    instance.upsert(
        document,
        [[0.8, 0.6, 0.0], [0.6, 0.8, 0.0]],
    )

    results = instance.search_dense(
        query_embedding=[1.0, 0.0, 0.0],
        limit=5,
        score_threshold=score_threshold,
    )

    assert len(results) == expected_count
    assert all(result.score >= score_threshold for result in results)
    assert [result.chunk for result in results] == (document.chunks[:expected_count])


def test_search_dense_returns_empty_results_for_empty_collection(store):
    instance, _ = store

    results = instance.search_dense(
        query_embedding=[1.0, 0.0, 0.0],
        limit=5,
    )

    assert results == []


@pytest.fixture
def bm25_document():
    texts = [
        "incident incident incident recovery",
        "incident recovery service policy",
        "database backup retention policy",
    ]

    return PreparedDocument(
        document_id=UUID("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"),
        content_hash="c" * 64,
        source="operations.pdf",
        chunks=[
            DocumentChunk(
                text=text,
                contextualized_text=f"Operations\n{text}",
                source="operations.pdf",
                page_numbers=[index + 1],
                headings=["Operations"],
                chunk_index=index,
            )
            for index, text in enumerate(texts)
        ],
    )


@pytest.fixture
def bm25_store(store, bm25_document):
    instance, _ = store

    instance.upsert(
        document=bm25_document,
        embeddings=[[1.0, 0.0, 0.0]] * len(bm25_document.chunks),
    )

    return instance


def test_search_bm25_returns_ranked_results(bm25_store, bm25_document):
    results = bm25_store.search_bm25(
        query="incident",
        limit=5,
    )

    assert len(results) == 2

    assert [result.chunk_id for result in results] == [
        uuid5(bm25_document.document_id, str(chunk.chunk_index))
        for chunk in bm25_document.chunks[:2]
    ]

    assert all(result.document_id == bm25_document.document_id for result in results)

    assert results[0].score > results[1].score > 0


def test_search_bm25_is_case_insensitive(bm25_store):
    lowercase_results = bm25_store.search_bm25(
        query="incident",
        limit=5,
    )

    uppercase_results = bm25_store.search_bm25(
        query="INCIDENT",
        limit=5,
    )

    assert len(lowercase_results) == 2
    assert uppercase_results == lowercase_results


def test_search_bm25_respects_limit(bm25_store, bm25_document):
    results = bm25_store.search_bm25(
        query="incident",
        limit=1,
    )

    assert len(results) == 1
    assert results[0].chunk == bm25_document.chunks[0]


def test_search_bm25_returns_empty_results(bm25_store):
    results = bm25_store.search_bm25(
        query="cryptography",
        limit=5,
    )

    assert results == []


@pytest.mark.parametrize("field_name", ["document_id", "source"])
def test_search_bm25_filters_by_metadata(bm25_store, bm25_document, another_document, field_name):
    excluded_document = another_document.model_copy(
        update={
            "chunks": [
                another_document.chunks[0].model_copy(
                    update={
                        "text": "incident incident incident incident",
                        "contextualized_text": ("Operations\nincident incident incident incident"),
                    }
                )
            ]
        }
    )

    bm25_store.upsert(
        document=excluded_document,
        embeddings=[[1.0, 0.0, 0.0]],
    )

    field_value = (
        str(bm25_document.document_id) if field_name == "document_id" else bm25_document.source
    )

    query_filter = models.Filter(
        must=[
            models.FieldCondition(
                key=field_name,
                match=models.MatchValue(value=field_value),
            )
        ]
    )

    results = bm25_store.search_bm25(
        query="incident",
        limit=2,
        query_filter=query_filter,
    )

    assert [result.chunk for result in results] == (bm25_document.chunks[:2])

    assert all(result.document_id == bm25_document.document_id for result in results)


def test_search_bm25_respects_score_threshold(bm25_store):
    baseline_results = bm25_store.search_bm25(
        query="incident",
        limit=5,
    )

    assert len(baseline_results) == 2

    high_score = baseline_results[0].score
    low_score = baseline_results[1].score

    assert high_score > low_score > 0

    threshold = (high_score + low_score) / 2

    results = bm25_store.search_bm25(
        query="incident",
        limit=5,
        score_threshold=threshold,
    )

    assert len(results) == 1
    assert results[0].chunk_id == baseline_results[0].chunk_id
    assert results[0].score >= threshold


def test_search_bm25_returns_empty_results_for_empty_collection(store):
    instance, _ = store

    results = instance.search_bm25(
        query="incident",
        limit=5,
    )

    assert results == []


@pytest.fixture
def hybrid_documents():
    corpus = [
        ("service.pdf", "service outage recovery procedure"),
        ("recovery.pdf", "incident incident recovery procedure"),
        ("incident.pdf", "incident incident incident procedure"),
        ("database.pdf", "database backup retention policy"),
    ]

    return [
        PreparedDocument(
            document_id=uuid5(UUID(int=0), source),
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
        for index, (source, text) in enumerate(corpus)
    ]


@pytest.fixture
def hybrid_store(store, hybrid_documents):
    instance, _ = store

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.8, 0.6, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
    ]

    for document, embedding in zip(hybrid_documents, embeddings, strict=True):
        instance.upsert(
            document=document,
            embeddings=[embedding],
        )

    return instance


def test_search_hybrid_combines_dense_and_bm25_rankings(hybrid_store, hybrid_documents):
    dense_results = hybrid_store.search_dense(
        query_embedding=[1.0, 0.0, 0.0],
        limit=2,
    )

    bm25_results = hybrid_store.search_bm25(
        query="incident",
        limit=2,
    )

    assert [result.document_id for result in dense_results] == [
        hybrid_documents[0].document_id,
        hybrid_documents[1].document_id,
    ]

    assert [result.document_id for result in bm25_results] == [
        hybrid_documents[2].document_id,
        hybrid_documents[1].document_id,
    ]

    results = hybrid_store.search_hybrid(
        query="incident",
        query_embedding=[1.0, 0.0, 0.0],
        limit=2,
        prefetch_limit=2,
    )

    assert len(results) == 2

    assert results[0].document_id == hybrid_documents[1].document_id
    assert results[0].chunk == hybrid_documents[1].chunks[0]
    assert results[0].chunk_id == uuid5(hybrid_documents[1].document_id, "0")

    assert results[0].score > results[1].score > 0

    assert results[1].document_id in {
        hybrid_documents[0].document_id,
        hybrid_documents[2].document_id,
    }


def test_search_hybrid_deduplicates_candidates(hybrid_store, hybrid_documents):
    results = hybrid_store.search_hybrid(
        query="incident",
        query_embedding=[1.0, 0.0, 0.0],
        limit=4,
        prefetch_limit=4,
    )

    assert len(results) == 4
    assert len({result.chunk_id for result in results}) == 4

    assert {result.document_id for result in results} == {
        document.document_id for document in hybrid_documents
    }

    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)


def test_search_hybrid_respects_limit(hybrid_store, hybrid_documents):
    results = hybrid_store.search_hybrid(
        query="incident",
        query_embedding=[1.0, 0.0, 0.0],
        limit=1,
        prefetch_limit=2,
    )

    assert len(results) == 1
    assert results[0].document_id == hybrid_documents[1].document_id


@pytest.mark.parametrize("field_name", ["document_id", "source"])
def test_search_hybrid_filters_before_candidate_selection(
    hybrid_store, hybrid_documents, field_name
):
    eligible_document = hybrid_documents[1]

    field_value = (
        str(eligible_document.document_id)
        if field_name == "document_id"
        else eligible_document.source
    )

    query_filter = models.Filter(
        must=[
            models.FieldCondition(
                key=field_name,
                match=models.MatchValue(value=field_value),
            )
        ]
    )

    results = hybrid_store.search_hybrid(
        query="incident",
        query_embedding=[1.0, 0.0, 0.0],
        limit=1,
        prefetch_limit=1,
        query_filter=query_filter,
    )

    assert len(results) == 1
    assert results[0].document_id == eligible_document.document_id
    assert results[0].chunk == eligible_document.chunks[0]
    assert results[0].score == pytest.approx(1.0)


def test_search_hybrid_respects_score_threshold(hybrid_store):
    baseline_results = hybrid_store.search_hybrid(
        query="incident",
        query_embedding=[1.0, 0.0, 0.0],
        limit=2,
        prefetch_limit=2,
    )

    assert len(baseline_results) == 2

    high_score = baseline_results[0].score
    low_score = baseline_results[1].score

    assert high_score > low_score > 0

    threshold = (high_score + low_score) / 2

    results = hybrid_store.search_hybrid(
        query="incident",
        query_embedding=[1.0, 0.0, 0.0],
        limit=2,
        prefetch_limit=2,
        score_threshold=threshold,
    )

    assert len(results) == 1
    assert results[0].chunk_id == baseline_results[0].chunk_id
    assert results[0].score >= threshold


def test_search_hybrid_returns_dense_candidates_without_lexical_matches(
    hybrid_store,
):
    bm25_results = hybrid_store.search_bm25(
        query="cryptography",
        limit=2,
    )

    assert bm25_results == []

    dense_results = hybrid_store.search_dense(
        query_embedding=[1.0, 0.0, 0.0],
        limit=2,
    )

    results = hybrid_store.search_hybrid(
        query="cryptography",
        query_embedding=[1.0, 0.0, 0.0],
        limit=2,
        prefetch_limit=2,
    )

    assert len(results) == 2

    assert [result.chunk_id for result in results] == [result.chunk_id for result in dense_results]

    assert results[0].score > results[1].score > 0


def test_search_hybrid_returns_empty_results_for_empty_collection(store):
    instance, _ = store

    results = instance.search_hybrid(
        query="incident",
        query_embedding=[1.0, 0.0, 0.0],
        limit=5,
        prefetch_limit=20,
    )

    assert results == []
