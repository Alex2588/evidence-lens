import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from evaluation.config import EvaluationSettings
from evaluation.llm import initialize_evaluator_llm

_MODULE = "evaluation.llm"


@pytest.fixture
def settings():
    return EvaluationSettings(
        judge_model="test-model",
        judge_base_url="http://localhost:11434",
        judge_temperature=0.2,
        judge_max_output_tokens=2048,
    )


@pytest.fixture
def components():
    with (
        patch(f"{_MODULE}.AsyncOpenAI", autospec=True) as client_class,
        patch(f"{_MODULE}.llm_factory", autospec=True) as factory,
    ):
        client = client_class.return_value
        client.__aenter__.return_value = client

        yield SimpleNamespace(
            client_class=client_class,
            client=client,
            factory=factory,
        )


def test_initialize_evaluator_llm_configures_client(
    settings,
    components,
):
    async def run():
        async with initialize_evaluator_llm(settings):
            pass

    asyncio.run(run())

    components.client_class.assert_called_once_with(
        base_url="http://localhost:11434/v1",
        api_key="ollama",
    )


@pytest.mark.parametrize(
    "base_url",
    [
        "http://localhost:11434",
        "http://localhost:11434/",
    ],
)
def test_initialize_evaluator_llm_normalizes_base_url(
    settings,
    components,
    base_url,
):
    settings.judge_base_url = base_url

    async def run():
        async with initialize_evaluator_llm(settings):
            pass

    asyncio.run(run())

    components.client_class.assert_called_once_with(
        base_url="http://localhost:11434/v1",
        api_key="ollama",
    )


def test_initialize_evaluator_llm_configures_factory(
    settings,
    components,
):
    async def run():
        async with initialize_evaluator_llm(settings):
            pass

    asyncio.run(run())

    components.factory.assert_called_once_with(
        model=settings.judge_model,
        provider="openai",
        client=components.client,
        temperature=settings.judge_temperature,
        max_tokens=settings.judge_max_output_tokens,
    )


def test_initialize_evaluator_llm_returns_evaluator(
    settings,
    components,
):
    async def run():
        async with initialize_evaluator_llm(settings) as evaluator:
            assert evaluator is components.factory.return_value

    asyncio.run(run())


def test_initialize_evaluator_llm_keeps_client_open_inside_context(
    settings,
    components,
):
    async def run():
        async with initialize_evaluator_llm(settings):
            components.client.__aenter__.assert_awaited_once()
            components.client.__aexit__.assert_not_awaited()

    asyncio.run(run())


def test_initialize_evaluator_llm_closes_client_on_exit(
    settings,
    components,
):
    async def run():
        async with initialize_evaluator_llm(settings):
            pass

    asyncio.run(run())

    components.client.__aexit__.assert_awaited_once_with(
        None,
        None,
        None,
    )


def test_initialize_evaluator_llm_propagates_client_initialization_error(
    settings,
    components,
):
    components.client_class.side_effect = RuntimeError("Client initialization failed")

    async def run():
        async with initialize_evaluator_llm(settings):
            pytest.fail("Evaluator must not initialize")

    with pytest.raises(RuntimeError, match="Client initialization failed"):
        asyncio.run(run())

    components.factory.assert_not_called()


def test_initialize_evaluator_llm_closes_client_on_factory_failure(
    settings,
    components,
):
    components.factory.side_effect = RuntimeError("Evaluator initialization failed")

    async def run():
        async with initialize_evaluator_llm(settings):
            pytest.fail("Evaluator must not initialize")

    with pytest.raises(RuntimeError, match="Evaluator initialization failed"):
        asyncio.run(run())

    components.client.__aexit__.assert_awaited_once()


def test_initialize_evaluator_llm_closes_client_on_evaluation_error(
    settings,
    components,
):
    async def run():
        async with initialize_evaluator_llm(settings):
            raise RuntimeError("Evaluation failed")

    with pytest.raises(RuntimeError, match="Evaluation failed"):
        asyncio.run(run())

    components.client.__aexit__.assert_awaited_once()


@pytest.mark.parametrize(
    "reasoning_effort",
    [None, "none", "low", "medium", "high"],
)
def test_initialize_evaluator_llm_forwards_reasoning_effort(
    reasoning_effort,
):
    settings = EvaluationSettings(
        judge_reasoning_effort=reasoning_effort,
    )

    with (
        patch("evaluation.llm.AsyncOpenAI", autospec=True),
        patch("evaluation.llm.llm_factory", autospec=True) as factory,
    ):

        async def run():
            async with initialize_evaluator_llm(settings):
                pass

        asyncio.run(run())

    factory.assert_called_once()

    kwargs = factory.call_args.kwargs

    if reasoning_effort is None:
        assert "reasoning_effort" not in kwargs
    else:
        assert kwargs["reasoning_effort"] == reasoning_effort
