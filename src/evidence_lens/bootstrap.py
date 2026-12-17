from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

from evidence_lens.config import get_settings
from evidence_lens.generation.context import ContextBuilder
from evidence_lens.generation.generator import AnswerGenerator
from evidence_lens.generation.tokenizer import TokenCounter
from evidence_lens.ingestion.preparation.pipeline import (
    DocumentPreparationPipeline,
)
from evidence_lens.ingestion.service import DocumentIngestionService
from evidence_lens.pipeline import RAGPipeline
from evidence_lens.retrieval.embeddings import EmbeddingService
from evidence_lens.retrieval.hybrid import HybridRetriever
from evidence_lens.retrieval.qdrant_store import QdrantStore


@dataclass(frozen=True)
class ApplicationServices:
    ingestion: DocumentIngestionService
    rag: RAGPipeline


@contextmanager
def bootstrap() -> Generator[ApplicationServices, None, None]:
    """Initialize application services and manage their resource lifetimes."""

    settings = get_settings()

    with ExitStack() as stack:
        qdrant_store = QdrantStore()
        stack.callback(qdrant_store.close)
        qdrant_store.initialize_collection()

        preparation_pipeline = DocumentPreparationPipeline()
        stack.callback(preparation_pipeline.close)

        embedding_service = EmbeddingService()
        token_counter = TokenCounter()

        retriever = HybridRetriever(
            embedding_service=embedding_service,
            qdrant_store=qdrant_store,
            prefetch_limit=settings.hybrid_prefetch_limit,
        )

        context_builder = ContextBuilder(
            token_counter=token_counter,
        )

        answer_generator = AnswerGenerator(
            token_counter=token_counter,
        )

        ingestion_service = DocumentIngestionService(
            preparation_pipeline=preparation_pipeline,
            embedding_service=embedding_service,
            qdrant_store=qdrant_store,
        )

        rag_pipeline = RAGPipeline(
            retriever=retriever,
            context_builder=context_builder,
            answer_generator=answer_generator,
        )

        yield ApplicationServices(
            ingestion=ingestion_service,
            rag=rag_pipeline,
        )
