from types import SimpleNamespace
from unittest.mock import call, patch
from uuid import UUID, uuid5

import pytest
from qdrant_client import models
from qdrant_client.http.models import QueryResponse

from evidence_lens.models import DocumentChunk, PreparedDocument, SearchResult
from evidence_lens.retrieval.qdrant_store import QdrantStore

_MODULE = "evidence_lens.retrieval.qdrant_store"
_URL = "http://localhost:6333"
_COLLECTION_NAME = "test_collection"
_EMBEDDING_DIMENSIONS = 3


@pytest.fixture
def store():
    with patch(f"{_MODULE}.QdrantClient", autospec=True) as client_class:
        instance = QdrantStore(
            url=_URL,
            collection_name=_COLLECTION_NAME,
            embedding_dimensions=_EMBEDDING_DIMENSIONS,
        )
        yield instance, client_class.return_value


def test_store_uses_supplied_configuration():
    with patch(f"{_MODULE}.QdrantClient", autospec=True) as client_class:
        instance = QdrantStore(
            url="http://localhost:12345",
            collection_name="custom_collection",
            embedding_dimensions=4,
        )
        client = client_class.return_value
        client.collection_exists.return_value = False

        instance.initialize_collection()

    client_class.assert_called_once_with(url="http://localhost:12345")
    client.collection_exists.assert_called_once_with("custom_collection")
    client.create_collection.assert_called_once_with(
        collection_name="custom_collection",
        vectors_config=models.VectorParams(
            size=4,
            distance=models.Distance.COSINE,
        ),
    )


@pytest.mark.parametrize("embedding_dimensions", [0, -1, -10])
def test_store_rejects_invalid_embedding_dimensions(embedding_dimensions):
    with (
        patch(f"{_MODULE}.QdrantClient", autospec=True) as client_class,
        pytest.raises(ValueError, match="Embedding dimensions must be at least 1"),
    ):
        QdrantStore(
            url=_URL,
            collection_name=_COLLECTION_NAME,
            embedding_dimensions=embedding_dimensions,
        )

    client_class.assert_not_called()


def make_collection(vectors_config):
    return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=vectors_config)))


def test_initialize_creates_missing_collection(store):
    instance, client = store
    client.collection_exists.return_value = False

    instance.initialize_collection()

    client.create_collection.assert_called_once_with(
        collection_name="test_collection",
        vectors_config=models.VectorParams(
            size=3,
            distance=models.Distance.COSINE,
        ),
    )


def test_initialize_reuses_compatible_collection(store):
    instance, client = store
    client.collection_exists.return_value = True
    client.get_collection.return_value = make_collection(
        models.VectorParams(
            size=3,
            distance=models.Distance.COSINE,
        )
    )

    instance.initialize_collection()

    client.create_collection.assert_not_called()
    client.get_collection.assert_called_once_with("test_collection")


@pytest.mark.parametrize(
    ("vectors_config", "message"),
    [
        (
            {"dense": models.VectorParams(size=3, distance=models.Distance.COSINE)},
            "must use a single unnamed dense vector",
        ),
        (
            models.VectorParams(size=4, distance=models.Distance.COSINE),
            "incompatible vector dimensions",
        ),
        (
            models.VectorParams(size=3, distance=models.Distance.EUCLID),
            "incompatible distance metric",
        ),
    ],
)
def test_initialize_rejects_incompatible_collection(store, vectors_config, message):
    instance, client = store
    client.collection_exists.return_value = True
    client.get_collection.return_value = make_collection(vectors_config)

    with pytest.raises(ValueError, match=message):
        instance.initialize_collection()

    client.create_collection.assert_not_called()
    client.delete_collection.assert_not_called()
    client.create_payload_index.assert_not_called()


@pytest.mark.parametrize("collection_exists", [True, False])
def test_initialize_creates_payload_indexes(store, collection_exists):
    instance, client = store
    client.collection_exists.return_value = collection_exists
    client.get_collection.return_value = make_collection(
        models.VectorParams(
            size=3,
            distance=models.Distance.COSINE,
        )
    )

    instance.initialize_collection()

    client.create_payload_index.assert_has_calls(
        [
            call(
                collection_name="test_collection",
                field_name="document_id",
                field_schema=models.PayloadSchemaType.UUID,
                wait=True,
            ),
            call(
                collection_name="test_collection",
                field_name="source",
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            ),
            call(
                collection_name="test_collection",
                field_name="contextualized_text",
                field_schema=models.TextIndexParams(
                    type=models.TextIndexType.TEXT,
                    tokenizer=models.TokenizerType.WORD,
                    lowercase=True,
                    scoring=models.TextScoringParams(
                        type=models.TextScoringType.BM25,
                    ),
                ),
                wait=True,
            ),
        ],
        any_order=True,
    )
    assert client.create_payload_index.call_count == 3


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
                page_numbers=[1],
                headings=["Purpose"],
                chunk_index=index,
            )
            for index in range(2)
        ],
    )


def test_upsert_persists_points(store, document):
    instance, client = store
    embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]

    instance.upsert(document, embeddings)

    expected_points = [
        models.PointStruct(
            id=str(uuid5(document.document_id, str(chunk.chunk_index))),
            vector=embedding,
            payload={
                **chunk.model_dump(mode="json"),
                "document_id": str(document.document_id),
            },
        )
        for chunk, embedding in zip(document.chunks, embeddings, strict=True)
    ]

    client.upsert.assert_called_once_with(
        collection_name="test_collection",
        points=expected_points,
        wait=True,
    )


def test_upsert_generates_deterministic_ids(store, document):
    instance, client = store
    embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]

    instance.upsert(document, embeddings)
    instance.upsert(document, embeddings)

    first_call, second_call = client.upsert.call_args_list

    first_ids = [point.id for point in first_call.kwargs["points"]]
    second_ids = [point.id for point in second_call.kwargs["points"]]

    assert first_ids == second_ids
    assert len(set(first_ids)) == len(document.chunks)


@pytest.mark.parametrize(
    "embeddings",
    [
        [],
        [[0.1, 0.2, 0.3]],
        [[0.1, 0.2, 0.3]] * 3,
    ],
)
def test_upsert_rejects_embedding_count_mismatch(store, document, embeddings):
    instance, client = store

    with pytest.raises(ValueError, match="Expected 2 embeddings"):
        instance.upsert(document, embeddings)

    client.upsert.assert_not_called()


@pytest.mark.parametrize(
    "invalid_embedding",
    [
        [],
        [0.1, 0.2],
        [0.1, 0.2, 0.3, 0.4],
    ],
)
def test_upsert_rejects_invalid_dimensions(store, document, invalid_embedding):
    instance, client = store
    embeddings = [[0.1, 0.2, 0.3], invalid_embedding]

    with pytest.raises(ValueError, match="incompatible embedding dimensions"):
        instance.upsert(document, embeddings)

    client.upsert.assert_not_called()


def test_upsert_skips_empty_document(store, document):
    instance, client = store
    empty_document = document.model_copy(update={"chunks": []})

    instance.upsert(empty_document, [])

    client.upsert.assert_not_called()


def test_upsert_propagates_client_error(store, document):
    instance, client = store
    client.upsert.side_effect = RuntimeError("Qdrant unavailable")
    embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]

    with pytest.raises(RuntimeError, match="Qdrant unavailable"):
        instance.upsert(document, embeddings)


@pytest.fixture
def scored_points(document):
    return [
        models.ScoredPoint(
            id=str(uuid5(document.document_id, str(chunk.chunk_index))),
            version=1,
            score=score,
            payload={
                **chunk.model_dump(mode="json"),
                "document_id": str(document.document_id),
            },
        )
        for chunk, score in zip(document.chunks, [0.95, 0.75], strict=True)
    ]


def test_search_dense_returns_ranked_results(store, document, scored_points):
    instance, client = store
    client.query_points.return_value = QueryResponse(points=scored_points)

    results = instance.search_dense([0.1, 0.2, 0.3], limit=2)

    assert results == [
        SearchResult(
            chunk_id=uuid5(document.document_id, str(chunk.chunk_index)),
            document_id=document.document_id,
            chunk=chunk,
            score=score,
        )
        for chunk, score in zip(document.chunks, [0.95, 0.75], strict=True)
    ]


def test_search_dense_returns_empty_results(store):
    instance, client = store
    client.query_points.return_value = QueryResponse(points=[])

    assert instance.search_dense([0.1, 0.2, 0.3], limit=5) == []


def test_search_dense_forwards_query_parameters(store, document):
    instance, client = store
    client.query_points.return_value = QueryResponse(points=[])

    query_embedding = [0.1, 0.2, 0.3]
    query_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=str(document.document_id)),
            )
        ]
    )

    instance.search_dense(
        query_embedding=query_embedding,
        limit=5,
        query_filter=query_filter,
        score_threshold=0.7,
    )

    client.query_points.assert_called_once_with(
        collection_name="test_collection",
        query=query_embedding,
        limit=5,
        with_payload=True,
        with_vectors=False,
        query_filter=query_filter,
        score_threshold=0.7,
    )


@pytest.mark.parametrize(
    "query_embedding",
    [[], [0.1, 0.2], [0.1, 0.2, 0.3, 0.4]],
)
def test_search_dense_rejects_invalid_dimensions(store, query_embedding):
    instance, client = store

    with pytest.raises(ValueError, match="incompatible embedding dimensions"):
        instance.search_dense(query_embedding, limit=5)

    client.query_points.assert_not_called()


@pytest.mark.parametrize("limit", [0, -1])
def test_search_dense_rejects_invalid_limit(store, limit):
    instance, client = store

    with pytest.raises(ValueError, match="Results limit must be at least 1"):
        instance.search_dense([0.1, 0.2, 0.3], limit=limit)

    client.query_points.assert_not_called()


def test_search_dense_rejects_missing_payload(store, scored_points):
    instance, client = store
    point = scored_points[0].model_copy(update={"payload": None})

    client.query_points.return_value = QueryResponse(points=[point])

    with pytest.raises(RuntimeError, match="has no payload"):
        instance.search_dense([0.1, 0.2, 0.3], limit=5)


def test_search_dense_propagates_client_error(store):
    instance, client = store
    client.query_points.side_effect = RuntimeError("Qdrant unavailable")

    with pytest.raises(RuntimeError, match="Qdrant unavailable"):
        instance.search_dense([0.1, 0.2, 0.3], limit=5)


def test_search_bm25_returns_ranked_results(store, document, scored_points):
    instance, client = store
    client.query_points.return_value = QueryResponse(points=scored_points)

    results = instance.search_bm25(
        query="Incident policy",
        limit=2,
    )

    assert results == [
        SearchResult(
            chunk_id=uuid5(document.document_id, str(chunk.chunk_index)),
            document_id=document.document_id,
            chunk=chunk,
            score=score,
        )
        for chunk, score in zip(document.chunks, [0.95, 0.75], strict=True)
    ]

    client.query_points.assert_called_once_with(
        collection_name="test_collection",
        query=models.TextQuery(text="Incident policy"),
        using="contextualized_text",
        limit=2,
        with_payload=True,
        with_vectors=False,
        query_filter=None,
        score_threshold=None,
    )


def test_search_bm25_forwards_optional_parameters(store, document):
    instance, client = store
    client.query_points.return_value = QueryResponse(points=[])

    query_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(
                    value=str(document.document_id),
                ),
            )
        ]
    )

    instance.search_bm25(
        query="Incident policy",
        limit=5,
        query_filter=query_filter,
        score_threshold=1.5,
    )

    client.query_points.assert_called_once_with(
        collection_name="test_collection",
        query=models.TextQuery(text="Incident policy"),
        using="contextualized_text",
        limit=5,
        with_payload=True,
        with_vectors=False,
        query_filter=query_filter,
        score_threshold=1.5,
    )


@pytest.mark.parametrize("query", ["", "   ", "\t\n"])
def test_search_bm25_rejects_blank_query(store, query):
    instance, client = store

    with pytest.raises(ValueError, match="Query cannot be empty"):
        instance.search_bm25(query=query, limit=5)

    client.query_points.assert_not_called()


@pytest.mark.parametrize("limit", [0, -1])
def test_search_bm25_rejects_invalid_limit(store, limit):
    instance, client = store

    with pytest.raises(ValueError, match="Results limit must be at least 1"):
        instance.search_bm25(
            query="Incident policy",
            limit=limit,
        )

    client.query_points.assert_not_called()


def test_search_bm25_returns_empty_results(store):
    instance, client = store
    client.query_points.return_value = QueryResponse(points=[])

    results = instance.search_bm25(
        query="Unknown terminology",
        limit=5,
    )

    assert results == []


def test_search_bm25_propagates_client_error(store):
    instance, client = store
    client.query_points.side_effect = RuntimeError("Qdrant unavailable")

    with pytest.raises(RuntimeError, match="Qdrant unavailable"):
        instance.search_bm25(
            query="Incident policy",
            limit=5,
        )


def test_search_hybrid_returns_ranked_results(store, document, scored_points):
    instance, client = store
    client.query_points.return_value = QueryResponse(points=scored_points)

    results = instance.search_hybrid(
        query="Incident policy",
        query_embedding=[0.1, 0.2, 0.3],
        limit=2,
        prefetch_limit=20,
    )

    assert results == [
        SearchResult(
            chunk_id=uuid5(document.document_id, str(chunk.chunk_index)),
            document_id=document.document_id,
            chunk=chunk,
            score=score,
        )
        for chunk, score in zip(document.chunks, [0.95, 0.75], strict=True)
    ]

    client.query_points.assert_called_once_with(
        collection_name="test_collection",
        prefetch=[
            models.Prefetch(
                query=[0.1, 0.2, 0.3],
                limit=20,
                filter=None,
            ),
            models.Prefetch(
                query=models.TextQuery(text="Incident policy"),
                using="contextualized_text",
                limit=20,
                filter=None,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=2,
        with_payload=True,
        with_vectors=False,
        score_threshold=None,
    )


def test_search_hybrid_forwards_optional_parameters(store, document):
    instance, client = store
    client.query_points.return_value = QueryResponse(points=[])

    query_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(
                    value=str(document.document_id),
                ),
            )
        ]
    )

    instance.search_hybrid(
        query="Incident policy",
        query_embedding=[0.1, 0.2, 0.3],
        limit=5,
        prefetch_limit=20,
        query_filter=query_filter,
        score_threshold=0.5,
    )

    client.query_points.assert_called_once_with(
        collection_name="test_collection",
        prefetch=[
            models.Prefetch(
                query=[0.1, 0.2, 0.3],
                limit=20,
                filter=query_filter,
            ),
            models.Prefetch(
                query=models.TextQuery(text="Incident policy"),
                using="contextualized_text",
                limit=20,
                filter=query_filter,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=5,
        with_payload=True,
        with_vectors=False,
        score_threshold=0.5,
    )


@pytest.mark.parametrize("query", ["", "   ", "\t\n"])
def test_search_hybrid_rejects_blank_query(store, query):
    instance, client = store

    with pytest.raises(ValueError, match="Query cannot be empty"):
        instance.search_hybrid(
            query=query,
            query_embedding=[0.1, 0.2, 0.3],
            limit=5,
            prefetch_limit=20,
        )

    client.query_points.assert_not_called()


@pytest.mark.parametrize(
    "query_embedding",
    [
        [],
        [0.1, 0.2],
        [0.1, 0.2, 0.3, 0.4],
    ],
)
def test_search_hybrid_rejects_invalid_dimensions(store, query_embedding):
    instance, client = store

    with pytest.raises(ValueError, match="incompatible embedding dimensions"):
        instance.search_hybrid(
            query="Incident policy",
            query_embedding=query_embedding,
            limit=5,
            prefetch_limit=20,
        )

    client.query_points.assert_not_called()


@pytest.mark.parametrize("limit", [0, -1])
def test_search_hybrid_rejects_invalid_limit(store, limit):
    instance, client = store

    with pytest.raises(ValueError, match="Results limit must be at least 1"):
        instance.search_hybrid(
            query="Incident policy",
            query_embedding=[0.1, 0.2, 0.3],
            limit=limit,
            prefetch_limit=20,
        )

    client.query_points.assert_not_called()


@pytest.mark.parametrize("prefetch_limit", [-1, 0, 4])
def test_search_hybrid_rejects_insufficient_prefetch_limit(store, prefetch_limit):
    instance, client = store

    with pytest.raises(ValueError, match="Prefetch limit"):
        instance.search_hybrid(
            query="Incident policy",
            query_embedding=[0.1, 0.2, 0.3],
            limit=5,
            prefetch_limit=prefetch_limit,
        )

    client.query_points.assert_not_called()


def test_search_hybrid_accepts_prefetch_limit_equal_to_results_limit(store):
    instance, client = store
    client.query_points.return_value = QueryResponse(points=[])

    results = instance.search_hybrid(
        query="Incident policy",
        query_embedding=[0.1, 0.2, 0.3],
        limit=5,
        prefetch_limit=5,
    )

    assert results == []

    client.query_points.assert_called_once()

    prefetch = client.query_points.call_args.kwargs["prefetch"]

    assert len(prefetch) == 2
    assert all(branch.limit == 5 for branch in prefetch)


def test_search_hybrid_returns_empty_results(store):
    instance, client = store
    client.query_points.return_value = QueryResponse(points=[])

    results = instance.search_hybrid(
        query="Incident policy",
        query_embedding=[0.1, 0.2, 0.3],
        limit=5,
        prefetch_limit=20,
    )

    assert results == []
    client.query_points.assert_called_once()


def test_search_hybrid_propagates_client_error(store):
    instance, client = store
    client.query_points.side_effect = RuntimeError("Qdrant unavailable")

    with pytest.raises(RuntimeError, match="Qdrant unavailable"):
        instance.search_hybrid(
            query="Incident policy",
            query_embedding=[0.1, 0.2, 0.3],
            limit=5,
            prefetch_limit=20,
        )


def test_close_releases_client(store):
    instance, client = store

    instance.close()

    client.close.assert_called_once()
