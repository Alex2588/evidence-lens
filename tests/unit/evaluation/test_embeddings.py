import asyncio
from unittest.mock import patch

import pytest

from evaluation.config import EvaluationSettings
from evaluation.embeddings import initialize_evaluator_embeddings

_MODULE = "evaluation.embeddings"


@pytest.fixture
def settings():
    return EvaluationSettings(
        embedding_model="test-embedding-model",
        embedding_base_url="http://localhost:11434",
    )


@pytest.fixture
def components():
    with (
        patch(f"{_MODULE}.AsyncOpenAI", autospec=True) as client_class,
        patch(f"{_MODULE}.OpenAIEmbeddings", autospec=True) as embeddings_class,
    ):
        client = client_class.return_value
        client.__aenter__.return_value = client

        yield client_class, embeddings_class


@pytest.mark.parametrize(
    "base_url",
    [
        "http://localhost:11434",
        "http://localhost:11434/",
        "http://localhost:11434///",
    ],
)
def test_initializes_client_with_normalized_url(
    settings,
    components,
    base_url,
):
    client_class, _ = components
    settings.embedding_base_url = base_url

    async def run():
        async with initialize_evaluator_embeddings(settings):
            pass

    asyncio.run(run())

    client_class.assert_called_once_with(
        base_url="http://localhost:11434/v1",
        api_key="ollama",
    )


def test_initializes_embeddings_with_configured_model(
    settings,
    components,
):
    client_class, embeddings_class = components

    async def run():
        async with initialize_evaluator_embeddings(settings) as embeddings:
            assert embeddings is embeddings_class.return_value

    asyncio.run(run())

    embeddings_class.assert_called_once_with(
        model=settings.embedding_model,
        client=client_class.return_value,
    )


def test_keeps_client_open_inside_context(settings, components):
    client_class, _ = components
    client = client_class.return_value

    async def run():
        async with initialize_evaluator_embeddings(settings):
            client.__aenter__.assert_awaited_once_with()
            client.__aexit__.assert_not_awaited()

    asyncio.run(run())


def test_closes_client_on_success(settings, components):
    client_class, _ = components
    client = client_class.return_value

    async def run():
        async with initialize_evaluator_embeddings(settings):
            pass

    asyncio.run(run())

    client.__aexit__.assert_awaited_once_with(None, None, None)


def test_closes_client_on_embeddings_initialization_failure(
    settings,
    components,
):
    client_class, embeddings_class = components

    embeddings_class.side_effect = RuntimeError("Embeddings initialization failed")

    async def run():
        async with initialize_evaluator_embeddings(settings):
            pytest.fail("Initialization must not succeed")

    with pytest.raises(RuntimeError, match="Embeddings initialization failed"):
        asyncio.run(run())

    client_class.return_value.__aexit__.assert_awaited_once()


def test_closes_client_on_evaluation_failure(settings, components):
    client_class, _ = components

    async def run():
        async with initialize_evaluator_embeddings(settings):
            raise RuntimeError("Evaluation failed")

    with pytest.raises(RuntimeError, match="Evaluation failed"):
        asyncio.run(run())

    client_class.return_value.__aexit__.assert_awaited_once()
