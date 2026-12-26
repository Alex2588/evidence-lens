import asyncio
from dataclasses import dataclass
from math import isclose
from time import perf_counter

from evaluation.config import EvaluationSettings
from evaluation.llm import initialize_evaluator_llm
from evaluation.metrics.retrieval import (
    calculate_context_precision,
    calculate_context_recall,
)

_QUESTION = "What is the recovery target for Document Index and who owns it?"

_REFERENCE_ANSWER = "The recovery target is 60 minutes. Document Index is owned by the Search team."

_RECOVERY_CONTEXT = "Document Index has a recovery target of 60 minutes."
_OWNERSHIP_CONTEXT = "Document Index is owned by the Search team."
_COMPLETE_CONTEXT = f"{_RECOVERY_CONTEXT}\n{_OWNERSHIP_CONTEXT}"
_IRRELEVANT_CONTEXT = "Office supplies are ordered on Mondays."

_SCORE_TOLERANCE = 0.01


@dataclass(frozen=True)
class CalibrationCase:
    name: str
    retrieved_contexts: list[str]
    expected_precision: float
    expected_recall: float


_CASES = [
    CalibrationCase(
        name="Complete evidence",
        retrieved_contexts=[
            _RECOVERY_CONTEXT,
            _OWNERSHIP_CONTEXT,
        ],
        expected_precision=1.0,
        expected_recall=1.0,
    ),
    CalibrationCase(
        name="Partial evidence",
        retrieved_contexts=[
            _RECOVERY_CONTEXT,
        ],
        expected_precision=1.0,
        expected_recall=0.5,
    ),
    CalibrationCase(
        name="Irrelevant evidence",
        retrieved_contexts=[
            _IRRELEVANT_CONTEXT,
        ],
        expected_precision=0.0,
        expected_recall=0.0,
    ),
    CalibrationCase(
        name="Relevant evidence ranked first",
        retrieved_contexts=[
            _COMPLETE_CONTEXT,
            _IRRELEVANT_CONTEXT,
        ],
        expected_precision=1.0,
        expected_recall=1.0,
    ),
    CalibrationCase(
        name="Relevant evidence ranked second",
        retrieved_contexts=[
            _IRRELEVANT_CONTEXT,
            _COMPLETE_CONTEXT,
        ],
        expected_precision=0.5,
        expected_recall=1.0,
    ),
]


async def main() -> None:
    settings = EvaluationSettings()
    failed_cases: list[str] = []

    print(f"Evaluator model: {settings.judge_model}")
    print(f"Calibration cases: {len(_CASES)}")

    async with initialize_evaluator_llm(settings) as evaluator_llm:
        for case in _CASES:
            start = perf_counter()

            precision = await calculate_context_precision(
                question=_QUESTION,
                reference_answer=_REFERENCE_ANSWER,
                retrieved_contexts=case.retrieved_contexts,
                evaluator_llm=evaluator_llm,
            )

            recall = await calculate_context_recall(
                question=_QUESTION,
                reference_answer=_REFERENCE_ANSWER,
                retrieved_contexts=case.retrieved_contexts,
                evaluator_llm=evaluator_llm,
            )

            duration = perf_counter() - start

            precision_passed = isclose(
                precision,
                case.expected_precision,
                abs_tol=_SCORE_TOLERANCE,
            )

            recall_passed = isclose(
                recall,
                case.expected_recall,
                abs_tol=_SCORE_TOLERANCE,
            )

            passed = precision_passed and recall_passed

            if not passed:
                failed_cases.append(case.name)

            print(f"\nCase: {case.name}")
            print(f"Context Precision: {precision:.4f} (expected: {case.expected_precision:.4f})")
            print(f"Context Recall: {recall:.4f} (expected: {case.expected_recall:.4f})")
            print(f"Duration: {duration:.2f}s")
            print(f"Result: {'PASS' if passed else 'FAIL'}")

    print("\n--- Calibration summary ---")
    print(f"Passed: {len(_CASES) - len(failed_cases)}/{len(_CASES)}")

    if failed_cases:
        print("Failed cases:")

        for name in failed_cases:
            print(f"  - {name}")

        raise SystemExit(1)

    print("All calibration cases passed.")


if __name__ == "__main__":
    asyncio.run(main())
