from uuid import UUID, uuid5

from qdrant_client import QdrantClient, models

from evidence_lens.models import DocumentChunk, PreparedDocument, SearchResult


class QdrantStore:
    _BM25_TEXT_FIELD = "contextualized_text"

    def __init__(
        self,
        *,
        url: str,
        collection_name: str,
        embedding_dimensions: int,
    ) -> None:
        if embedding_dimensions <= 0:
            raise ValueError("Embedding dimensions must be at least 1")

        self._client = QdrantClient(url=url)
        self._collection_name = collection_name
        self._embedding_dimensions = embedding_dimensions

    def initialize_collection(self) -> None:
        if not self._client.collection_exists(self._collection_name):
            vectors_config = models.VectorParams(
                size=self._embedding_dimensions,
                distance=models.Distance.COSINE,
            )
            self._client.create_collection(
                collection_name=self._collection_name, vectors_config=vectors_config
            )
        else:
            self._validate_collection()

        self._initialize_payload_indexes()

    def upsert(self, document: PreparedDocument, embeddings: list[list[float]]) -> None:
        points = self._build_points(document=document, embeddings=embeddings)

        if not points:
            return

        self._client.upsert(
            collection_name=self._collection_name,
            points=points,
            wait=True,
        )

    def search_dense(
        self,
        query_embedding: list[float],
        limit: int,
        query_filter: models.Filter | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        if len(query_embedding) != self._embedding_dimensions:
            raise ValueError(
                f"Dense search query has incompatible embedding dimensions: "
                f"expected {self._embedding_dimensions}, got {len(query_embedding)}"
            )

        if limit <= 0:
            raise ValueError("Results limit must be at least 1")

        query_results = self._client.query_points(
            collection_name=self._collection_name,
            query=query_embedding,
            limit=limit,
            with_payload=True,
            with_vectors=False,
            query_filter=query_filter,
            score_threshold=score_threshold,
        )

        return [self._map_point(point) for point in query_results.points]

    def search_bm25(
        self,
        query: str,
        limit: int,
        query_filter: models.Filter | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if limit <= 0:
            raise ValueError("Results limit must be at least 1")

        query_results = self._client.query_points(
            collection_name=self._collection_name,
            query=models.TextQuery(text=query),
            using=self._BM25_TEXT_FIELD,
            limit=limit,
            with_payload=True,
            with_vectors=False,
            query_filter=query_filter,
            score_threshold=score_threshold,
        )

        return [self._map_point(point) for point in query_results.points]

    def search_hybrid(
        self,
        query: str,
        query_embedding: list[float],
        limit: int,
        prefetch_limit: int,
        query_filter: models.Filter | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchResult]:
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if len(query_embedding) != self._embedding_dimensions:
            raise ValueError(
                f"Hybrid search query has incompatible embedding dimensions: "
                f"expected {self._embedding_dimensions}, got {len(query_embedding)}"
            )

        if limit <= 0:
            raise ValueError("Results limit must be at least 1")

        if prefetch_limit < limit:
            raise ValueError(
                f"Prefetch limit ({prefetch_limit}) must be at least the results limit ({limit})"
            )

        prefetch = [
            models.Prefetch(
                query=query_embedding,
                limit=prefetch_limit,
                filter=query_filter,
            ),
            models.Prefetch(
                query=models.TextQuery(text=query),
                using=self._BM25_TEXT_FIELD,
                limit=prefetch_limit,
                filter=query_filter,
            ),
        ]

        query_results = self._client.query_points(
            collection_name=self._collection_name,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
            with_vectors=False,
            score_threshold=score_threshold,
        )

        return [self._map_point(point) for point in query_results.points]

    @staticmethod
    def _map_point(point: models.ScoredPoint) -> SearchResult:
        if point.payload is None:
            raise RuntimeError(f"Point '{point.id}' has no payload")

        return SearchResult(
            chunk_id=UUID(str(point.id)),
            score=point.score,
            document_id=point.payload["document_id"],
            chunk=DocumentChunk.model_validate(point.payload),
        )

    def _validate_collection(self) -> None:
        collection = self._client.get_collection(self._collection_name)
        vectors_config = collection.config.params.vectors

        if not isinstance(vectors_config, models.VectorParams):
            raise ValueError(
                f"Collection '{self._collection_name}' must use a single unnamed dense vector"
            )

        if vectors_config.size != self._embedding_dimensions:
            raise ValueError(
                f"Collection '{self._collection_name}' has incompatible vector dimensions: "
                f"expected {self._embedding_dimensions}, got {vectors_config.size}"
            )

        if vectors_config.distance != models.Distance.COSINE:
            raise ValueError(
                f"Collection '{self._collection_name}' has incompatible distance metric: "
                f"expected {models.Distance.COSINE}, got {vectors_config.distance}"
            )

    def _build_points(
        self, document: PreparedDocument, embeddings: list[list[float]]
    ) -> list[models.PointStruct]:
        if len(document.chunks) != len(embeddings):
            raise ValueError(f"Expected {len(document.chunks)} embeddings, got {len(embeddings)}")

        points: list[models.PointStruct] = []
        for chunk, embedding in zip(document.chunks, embeddings, strict=True):
            if len(embedding) != self._embedding_dimensions:
                raise ValueError(
                    f"Chunk {chunk.chunk_index} has incompatible embedding dimensions: "
                    f"expected {self._embedding_dimensions}, got {len(embedding)}"
                )

            point_id = uuid5(document.document_id, str(chunk.chunk_index))
            payload = chunk.model_dump(mode="json")
            payload["document_id"] = str(document.document_id)
            point = models.PointStruct(
                id=str(point_id),
                vector=embedding,
                payload=payload,
            )
            points.append(point)

        return points

    def _initialize_payload_indexes(self) -> None:
        self._client.create_payload_index(
            collection_name=self._collection_name,
            field_name="document_id",
            field_schema=models.PayloadSchemaType.UUID,
            wait=True,
        )

        self._client.create_payload_index(
            collection_name=self._collection_name,
            field_name="source",
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True,
        )

        self._client.create_payload_index(
            collection_name=self._collection_name,
            field_name=self._BM25_TEXT_FIELD,
            field_schema=models.TextIndexParams(
                type=models.TextIndexType.TEXT,
                tokenizer=models.TokenizerType.WORD,
                lowercase=True,
                scoring=models.TextScoringParams(
                    type=models.TextScoringType.BM25,
                ),
            ),
            wait=True,
        )

    def close(self) -> None:
        self._client.close()
