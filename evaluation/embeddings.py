from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from openai import AsyncOpenAI
from ragas.embeddings import OpenAIEmbeddings

from evaluation.config import EvaluationSettings


@asynccontextmanager
async def initialize_evaluator_embeddings(
    settings: EvaluationSettings,
) -> AsyncGenerator[OpenAIEmbeddings, None]:
    async with AsyncOpenAI(
        base_url=f"{settings.embedding_base_url.rstrip('/')}/v1",
        api_key="ollama",
    ) as client:
        embeddings = OpenAIEmbeddings(model=settings.embedding_model, client=client)

        yield embeddings
