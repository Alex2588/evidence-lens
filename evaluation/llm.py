from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import TypedDict

from openai import AsyncOpenAI
from ragas.llms import InstructorBaseRagasLLM, llm_factory

from evaluation.config import EvaluationSettings


class _JudgeModelKwargs(TypedDict, total=False):
    reasoning_effort: str


@asynccontextmanager
async def initialize_evaluator_llm(
    settings: EvaluationSettings,
) -> AsyncGenerator[InstructorBaseRagasLLM, None]:
    async with AsyncOpenAI(
        base_url=f"{settings.judge_base_url.rstrip('/')}/v1",
        api_key="ollama",
    ) as client:
        model_kwargs: _JudgeModelKwargs = {}

        if settings.judge_reasoning_effort is not None:
            model_kwargs["reasoning_effort"] = settings.judge_reasoning_effort

        evaluator_llm = llm_factory(
            model=settings.judge_model,
            provider="openai",
            client=client,
            temperature=settings.judge_temperature,
            max_tokens=settings.judge_max_output_tokens,
            **model_kwargs,
        )

        yield evaluator_llm
