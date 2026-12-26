from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from openai import AsyncOpenAI
from ragas.llms import InstructorBaseRagasLLM, llm_factory

from evaluation.config import EvaluationSettings


@asynccontextmanager
async def initialize_evaluator_llm(
    settings: EvaluationSettings,
) -> AsyncGenerator[InstructorBaseRagasLLM, None]:
    async with AsyncOpenAI(
        base_url=f"{settings.judge_base_url.rstrip('/')}/v1",
        api_key="ollama",
    ) as client:
        evaluator_llm = llm_factory(
            model=settings.judge_model,
            provider="openai",
            client=client,
            temperature=settings.judge_temperature,
            max_tokens=settings.judge_max_output_tokens,
        )

        yield evaluator_llm
