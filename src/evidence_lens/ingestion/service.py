from pathlib import Path

from evidence_lens.ingestion.preparation.pipeline import DocumentPreparationPipeline
from evidence_lens.models import DocumentIngestionResult
from evidence_lens.retrieval.embeddings import EmbeddingService
from evidence_lens.retrieval.vectorstore import QdrantVectorStore


class DocumentIngestionService:
    def __init__(
        self,
        preparation_pipeline: DocumentPreparationPipeline,
        embedding_service: EmbeddingService,
        vector_store: QdrantVectorStore,
    ) -> None:
        self._preparation_pipeline = preparation_pipeline
        self._embedding_service = embedding_service
        self._vector_store = vector_store

    def ingest(self, file_path: Path) -> DocumentIngestionResult:
        prepared_document = self._preparation_pipeline.prepare(file_path=file_path)

        if prepared_document.chunks:
            embeddings = self._embedding_service.embed_documents(
                [chunk.contextualized_text for chunk in prepared_document.chunks]
            )
            self._vector_store.upsert(document=prepared_document, embeddings=embeddings)

        return DocumentIngestionResult(
            document_id=prepared_document.document_id,
            source=prepared_document.source,
            chunk_count=len(prepared_document.chunks),
        )
