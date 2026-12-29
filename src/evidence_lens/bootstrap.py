from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

from evidence_lens.config import get_settings
from evidence_lens.generation.context import ContextBuilder
from evidence_lens.generation.generator import AnswerGenerator
from evidence_lens.generation.tokenizer import TokenCounter
from evidence_lens.ingestion.preparation.cache import DocumentCache
from evidence_lens.ingestion.preparation.chunker import DocumentChunker
from evidence_lens.ingestion.preparation.parser import DocumentParser
from evidence_lens.ingestion.preparation.pipeline import DocumentPreparationPipeline
from evidence_lens.ingestion.service import DocumentIngestionService
from evidence_lens.pipeline import RAGPipeline
from evidence_lens.retrieval.embeddings import EmbeddingService
from evidence_lens.retrieval.hybrid import HybridRetriever
from evidence_lens.retrieval.protocols import Retriever
from evidence_lens.retrieval.qdrant_store import QdrantStore


@dataclass(frozen=True)
class ApplicationServices:
    ingestion: DocumentIngestionService
    rag: RAGPipeline
    retriever: Retriever


@contextmanager
def bootstrap() -> Generator[ApplicationServices, None, None]:
    """Initialize application services and manage their resource lifetimes."""

    settings = get_settings()

    with ExitStack() as stack:
        qdrant_store = QdrantStore(
            url=settings.qdrant_url,
            collection_name=settings.qdrant_collection,
            embedding_dimensions=settings.embedding_dimensions,
        )
        stack.callback(qdrant_store.close)
        qdrant_store.initialize_collection()

        parser = DocumentParser()
        chunker = DocumentChunker(
            tokenizer_name=settings.embedding_tokenizer,
            max_tokens=settings.chunk_max_tokens,
        )

        cache = DocumentCache(
            cache_dir=settings.cache_dir,
            expire_days=settings.cache_expire_days,
        )
        stack.callback(cache.close)

        preparation_pipeline = DocumentPreparationPipeline(
            parser=parser,
            chunker=chunker,
            cache=cache,
        )

        embedding_service = EmbeddingService(
            model=settings.embedding_model,
            base_url=settings.ollama_base_url,
            batch_size=settings.embedding_batch_size,
        )
        token_counter = TokenCounter(
            tokenizer_name=settings.llm_tokenizer,
        )

        retriever = HybridRetriever(
            embedding_service=embedding_service,
            qdrant_store=qdrant_store,
            prefetch_limit=settings.hybrid_prefetch_limit,
        )

        context_builder = ContextBuilder(
            token_counter=token_counter,
            max_tokens=settings.context_max_tokens,
        )

        answer_generator = AnswerGenerator(
            token_counter=token_counter,
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            context_window=settings.llm_context_window,
            max_output_tokens=settings.llm_max_output_tokens,
            temperature=settings.llm_temperature,
            reasoning=settings.llm_reasoning,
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
            retriever=retriever,
        )
