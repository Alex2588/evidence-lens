import asyncio
from time import perf_counter

from pydantic import BaseModel, Field

from evaluation.config import EvaluationSettings
from evaluation.llm import initialize_evaluator_llm


class EvaluationVerdict(BaseModel):
    supported: bool
    reasoning: str = Field(min_length=1)


_CASES = [
    (
        "The recovery target for Document Index is 60 minutes.",
        True,
    ),
    (
        "The recovery target for Document Index is 15 minutes.",
        False,
    ),
    (
        "Document Index is backed up every 24 hours.",
        False,
    ),
]

_CONTEXT = """
Document Index has a recovery target of 60 minutes.
Document Index is owned by the Search team.
"""


async def main() -> None:
    settings = EvaluationSettings()

    print(f"Evaluator model: {settings.judge_model}")

    async with initialize_evaluator_llm(settings) as evaluator_llm:
        for claim, expected in _CASES:
            prompt = (
                "Determine whether the claim is supported by the supplied context. "
                "Use only the supplied context as evidence. "
                "Return supported=false if the claim is contradicted "
                "or cannot be established from the context.\n\n"
                f"Context:\n{_CONTEXT}\n\n"
                f"Claim:\n{claim}"
            )

            start = perf_counter()

            raw_result: object = await evaluator_llm.agenerate(
                prompt=prompt,
                response_model=EvaluationVerdict,
            )

            if not isinstance(raw_result, EvaluationVerdict):
                raise RuntimeError(f"Expected EvaluationVerdict, got {type(raw_result).__name__}")

            result = raw_result

            duration = perf_counter() - start

            print(f"\nClaim: {claim}")
            print(f"Expected: {expected}")
            print(f"Duration: {duration:.2f}s")
            print(result.model_dump_json(indent=4))

            if result.supported != expected:
                raise RuntimeError(f"Unexpected evaluation verdict for: {claim}")

    print("\nAll evaluator smoke checks passed.")


if __name__ == "__main__":
    asyncio.run(main())
