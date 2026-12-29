from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from evidence_lens.bootstrap import ApplicationServices, bootstrap
from evidence_lens.config import Settings

_MODULE = "evidence_lens.bootstrap"


@pytest.fixture
def settings(tmp_path):
    return Settings(
        cache_dir=tmp_path / "cache",
        cache_expire_days=14,
        embedding_model="test-embedding-model",
        embedding_tokenizer="test-embedding-tokenizer",
        embedding_dimensions=3,
        embedding_batch_size=16,
        chunk_max_tokens=256,
        qdrant_url="http://localhost:12345",
        qdrant_collection="test_collection",
        hybrid_prefetch_limit=30,
        ollama_base_url="http://localhost:12346",
        llm_model="test-llm-model",
        llm_tokenizer="test-llm-tokenizer",
        llm_context_window=4096,
        llm_max_output_tokens=512,
        llm_temperature=0.2,
        context_max_tokens=1024,
        llm_reasoning=True,
    )


@pytest.fixture
def components(settings):
    with (
        patch(
            f"{_MODULE}.get_settings",
            autospec=True,
            return_value=settings,
        ) as settings_loader,
        patch(f"{_MODULE}.QdrantStore", autospec=True) as qdrant_store,
        patch(f"{_MODULE}.DocumentParser", autospec=True) as parser,
        patch(f"{_MODULE}.DocumentChunker", autospec=True) as chunker,
        patch(f"{_MODULE}.DocumentCache", autospec=True) as cache,
        patch(f"{_MODULE}.DocumentPreparationPipeline", autospec=True) as preparation_pipeline,
        patch(f"{_MODULE}.EmbeddingService", autospec=True) as embedding_service,
        patch(f"{_MODULE}.TokenCounter", autospec=True) as token_counter,
        patch(f"{_MODULE}.HybridRetriever", autospec=True) as retriever,
        patch(f"{_MODULE}.ContextBuilder", autospec=True) as context_builder,
        patch(f"{_MODULE}.AnswerGenerator", autospec=True) as answer_generator,
        patch(f"{_MODULE}.DocumentIngestionService", autospec=True) as ingestion_service,
        patch(f"{_MODULE}.RAGPipeline", autospec=True) as rag_pipeline,
    ):
        yield SimpleNamespace(
            settings_loader=settings_loader,
            qdrant_store=qdrant_store,
            parser=parser,
            chunker=chunker,
            cache=cache,
            preparation_pipeline=preparation_pipeline,
            embedding_service=embedding_service,
            token_counter=token_counter,
            retriever=retriever,
            context_builder=context_builder,
            answer_generator=answer_generator,
            ingestion_service=ingestion_service,
            rag_pipeline=rag_pipeline,
        )


def test_bootstrap_returns_application_services(components):
    with bootstrap() as services:
        assert isinstance(services, ApplicationServices)
        assert services.ingestion is components.ingestion_service.return_value
        assert services.rag is components.rag_pipeline.return_value
        assert services.retriever is components.retriever.return_value


def test_bootstrap_initializes_dependencies_once(components):
    with bootstrap():
        for dependency in vars(components).values():
            dependency.assert_called_once()


def test_bootstrap_configures_qdrant_store(components, settings):
    with bootstrap():
        components.qdrant_store.assert_called_once_with(
            url=settings.qdrant_url,
            collection_name=settings.qdrant_collection,
            embedding_dimensions=settings.embedding_dimensions,
        )


def test_bootstrap_initializes_collection(components):
    with bootstrap():
        components.qdrant_store.return_value.initialize_collection.assert_called_once_with()


def test_bootstrap_configures_chunker(components, settings):
    with bootstrap():
        components.chunker.assert_called_once_with(
            tokenizer_name=settings.embedding_tokenizer,
            max_tokens=settings.chunk_max_tokens,
        )


def test_bootstrap_configures_cache(components, settings):
    with bootstrap():
        components.cache.assert_called_once_with(
            cache_dir=settings.cache_dir,
            expire_days=settings.cache_expire_days,
        )


def test_bootstrap_composes_preparation_pipeline(components):
    with bootstrap():
        components.preparation_pipeline.assert_called_once_with(
            parser=components.parser.return_value,
            chunker=components.chunker.return_value,
            cache=components.cache.return_value,
        )


def test_bootstrap_configures_embedding_service(components, settings):
    with bootstrap():
        components.embedding_service.assert_called_once_with(
            model=settings.embedding_model,
            base_url=settings.ollama_base_url,
            batch_size=settings.embedding_batch_size,
        )


def test_bootstrap_configures_token_counter(components, settings):
    with bootstrap():
        components.token_counter.assert_called_once_with(
            tokenizer_name=settings.llm_tokenizer,
        )


def test_bootstrap_composes_ingestion_service(components):
    with bootstrap():
        components.ingestion_service.assert_called_once_with(
            preparation_pipeline=components.preparation_pipeline.return_value,
            embedding_service=components.embedding_service.return_value,
            qdrant_store=components.qdrant_store.return_value,
        )


def test_bootstrap_composes_retriever(components, settings):
    with bootstrap():
        components.retriever.assert_called_once_with(
            embedding_service=components.embedding_service.return_value,
            qdrant_store=components.qdrant_store.return_value,
            prefetch_limit=settings.hybrid_prefetch_limit,
        )


def test_bootstrap_composes_context_builder(components, settings):
    with bootstrap():
        components.context_builder.assert_called_once_with(
            token_counter=components.token_counter.return_value,
            max_tokens=settings.context_max_tokens,
        )


def test_bootstrap_composes_answer_generator(components, settings):
    with bootstrap():
        components.answer_generator.assert_called_once_with(
            token_counter=components.token_counter.return_value,
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            context_window=settings.llm_context_window,
            max_output_tokens=settings.llm_max_output_tokens,
            temperature=settings.llm_temperature,
            reasoning=settings.llm_reasoning,
        )


def test_bootstrap_composes_rag_pipeline(components):
    with bootstrap():
        components.rag_pipeline.assert_called_once_with(
            retriever=components.retriever.return_value,
            context_builder=components.context_builder.return_value,
            answer_generator=components.answer_generator.return_value,
        )


def test_bootstrap_keeps_resources_open_inside_context(components):
    with bootstrap():
        components.qdrant_store.return_value.close.assert_not_called()
        components.cache.return_value.close.assert_not_called()


def test_bootstrap_closes_resources_on_exit(components):
    with bootstrap():
        pass

    components.qdrant_store.return_value.close.assert_called_once_with()
    components.cache.return_value.close.assert_called_once_with()


def test_bootstrap_closes_resources_in_reverse_order(components):
    cleanup = Mock()

    components.qdrant_store.return_value.close.side_effect = lambda: cleanup("qdrant")
    components.cache.return_value.close.side_effect = lambda: cleanup("cache")

    with bootstrap():
        pass

    assert [call.args[0] for call in cleanup.call_args_list] == [
        "cache",
        "qdrant",
    ]


def test_bootstrap_handles_qdrant_constructor_failure(components):
    components.qdrant_store.side_effect = RuntimeError("Qdrant client initialization failed")

    with pytest.raises(RuntimeError, match="Qdrant client initialization failed"), bootstrap():
        pytest.fail("Application must not start")

    components.qdrant_store.return_value.close.assert_not_called()
    components.parser.assert_not_called()
    components.chunker.assert_not_called()
    components.cache.assert_not_called()


def test_bootstrap_handles_collection_initialization_failure(components):
    components.qdrant_store.return_value.initialize_collection.side_effect = RuntimeError(
        "Collection initialization failed"
    )

    with pytest.raises(RuntimeError, match="Collection initialization failed"), bootstrap():
        pytest.fail("Application must not start")

    components.qdrant_store.return_value.close.assert_called_once_with()
    components.parser.assert_not_called()
    components.chunker.assert_not_called()
    components.cache.assert_not_called()


@pytest.mark.parametrize(
    "component_name",
    [
        "parser",
        "chunker",
        "cache",
    ],
)
def test_bootstrap_closes_store_when_preparation_dependency_fails(
    components,
    component_name,
):
    constructor = getattr(components, component_name)
    constructor.side_effect = RuntimeError("Preparation dependency initialization failed")

    with (
        pytest.raises(RuntimeError, match="Preparation dependency initialization failed"),
        bootstrap(),
    ):
        pytest.fail("Application must not start")

    components.qdrant_store.return_value.close.assert_called_once_with()
    components.cache.return_value.close.assert_not_called()
    components.preparation_pipeline.assert_not_called()
    components.embedding_service.assert_not_called()


@pytest.mark.parametrize(
    "component_name",
    [
        "preparation_pipeline",
        "embedding_service",
        "token_counter",
        "retriever",
        "context_builder",
        "answer_generator",
        "ingestion_service",
        "rag_pipeline",
    ],
)
def test_bootstrap_closes_resources_on_partial_startup_failure(
    components,
    component_name,
):
    constructor = getattr(components, component_name)
    constructor.side_effect = RuntimeError("Component initialization failed")

    with pytest.raises(RuntimeError, match="Component initialization failed"), bootstrap():
        pytest.fail("Application must not start")

    components.qdrant_store.return_value.close.assert_called_once_with()
    components.cache.return_value.close.assert_called_once_with()


def test_bootstrap_closes_resources_on_application_error(components):
    with pytest.raises(RuntimeError, match="Application failed"), bootstrap():
        raise RuntimeError("Application failed")

    components.qdrant_store.return_value.close.assert_called_once_with()
    components.cache.return_value.close.assert_called_once_with()


def test_bootstrap_continues_cleanup_when_close_fails(components):
    components.cache.return_value.close.side_effect = RuntimeError("Cache cleanup failed")

    with pytest.raises(RuntimeError, match="Cache cleanup failed"), bootstrap():
        pass

    components.cache.return_value.close.assert_called_once_with()
    components.qdrant_store.return_value.close.assert_called_once_with()
