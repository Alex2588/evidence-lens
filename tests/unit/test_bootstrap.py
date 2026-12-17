from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from evidence_lens.bootstrap import ApplicationServices, bootstrap
from evidence_lens.config import Settings

_MODULE = "evidence_lens.bootstrap"


@pytest.fixture
def settings():
    return Settings(hybrid_prefetch_limit=30)


@pytest.fixture
def components(settings):
    with (
        patch(f"{_MODULE}.get_settings", autospec=True, return_value=settings),
        patch(f"{_MODULE}.QdrantStore", autospec=True) as qdrant_store,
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
            qdrant_store=qdrant_store,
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


def test_bootstrap_initializes_components_once(components):
    with bootstrap():
        for constructor in vars(components).values():
            constructor.assert_called_once()


def test_bootstrap_initializes_collection(components):
    with bootstrap():
        components.qdrant_store.return_value.initialize_collection.assert_called_once_with()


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


def test_bootstrap_shares_token_counter(components):
    with bootstrap():
        token_counter = components.token_counter.return_value

        components.context_builder.assert_called_once_with(
            token_counter=token_counter,
        )
        components.answer_generator.assert_called_once_with(
            token_counter=token_counter,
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
        components.preparation_pipeline.return_value.close.assert_not_called()


def test_bootstrap_closes_resources_on_exit(components):
    with bootstrap():
        pass

    components.qdrant_store.return_value.close.assert_called_once_with()
    components.preparation_pipeline.return_value.close.assert_called_once_with()


def test_bootstrap_closes_resources_in_reverse_order(components):
    cleanup = Mock()

    components.qdrant_store.return_value.close.side_effect = lambda: cleanup("qdrant")
    components.preparation_pipeline.return_value.close.side_effect = lambda: cleanup("preparation")

    with bootstrap():
        pass

    assert [call.args[0] for call in cleanup.call_args_list] == [
        "preparation",
        "qdrant",
    ]


def test_bootstrap_handles_qdrant_constructor_failure(components):
    components.qdrant_store.side_effect = RuntimeError("Qdrant client initialization failed")

    with pytest.raises(RuntimeError, match="Qdrant client initialization failed"), bootstrap():
        pytest.fail("Application must not start")

    components.preparation_pipeline.assert_not_called()


def test_bootstrap_handles_collection_initialization_failure(components):
    components.qdrant_store.return_value.initialize_collection.side_effect = RuntimeError(
        "Collection initialization failed"
    )

    with pytest.raises(RuntimeError, match="Collection initialization failed"), bootstrap():
        pytest.fail("Application must not start")

    components.qdrant_store.return_value.close.assert_called_once_with()
    components.preparation_pipeline.assert_not_called()


def test_bootstrap_handles_preparation_pipeline_failure(components):
    components.preparation_pipeline.side_effect = RuntimeError(
        "Preparation pipeline initialization failed"
    )

    with (
        pytest.raises(RuntimeError, match="Preparation pipeline initialization failed"),
        bootstrap(),
    ):
        pytest.fail("Application must not start")

    components.qdrant_store.return_value.close.assert_called_once_with()
    components.embedding_service.assert_not_called()


@pytest.mark.parametrize(
    "component_name",
    [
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
    components.preparation_pipeline.return_value.close.assert_called_once_with()


def test_bootstrap_closes_resources_on_application_error(components):
    with pytest.raises(RuntimeError, match="Application failed"), bootstrap():
        raise RuntimeError("Application failed")

    components.qdrant_store.return_value.close.assert_called_once_with()
    components.preparation_pipeline.return_value.close.assert_called_once_with()


def test_bootstrap_continues_cleanup_when_close_fails(components):
    components.preparation_pipeline.return_value.close.side_effect = RuntimeError(
        "Cache cleanup failed"
    )

    with pytest.raises(RuntimeError, match="Cache cleanup failed"), bootstrap():
        pass

    components.preparation_pipeline.return_value.close.assert_called_once_with()
    components.qdrant_store.return_value.close.assert_called_once_with()
