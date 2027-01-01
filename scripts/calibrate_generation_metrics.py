import argparse
import asyncio
import json
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Literal

from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import InstructorBaseRagasLLM

from evaluation.config import EvaluationSettings
from evaluation.embeddings import initialize_evaluator_embeddings
from evaluation.llm import initialize_evaluator_llm
from evaluation.metrics.generation import (
    calculate_answer_correctness,
    calculate_answer_relevancy,
    calculate_faithfulness,
)
from evaluation.models import FaithfulnessVariant


@dataclass(frozen=True)
class CalibrationCase:
    name: str
    metric: Literal["faithfulness", "correctness", "relevancy"]
    question: str
    answer: str
    minimum_score: float
    maximum_score: float
    reference_answer: str | None = None
    retrieved_contexts: tuple[str, ...] = ()


_CASES = [
    CalibrationCase(
        name="Fully supported answer",
        metric="faithfulness",
        question="What is the recovery target for Document Index?",
        answer="The recovery target for Document Index is 60 minutes.",
        retrieved_contexts=("Document Index has a recovery target of 60 minutes.",),
        minimum_score=0.99,
        maximum_score=1.0,
    ),
    CalibrationCase(
        name="Contradicted answer",
        metric="faithfulness",
        question="What is the recovery target for Document Index?",
        answer="The recovery target for Document Index is 15 minutes.",
        retrieved_contexts=("Document Index has a recovery target of 60 minutes.",),
        minimum_score=0.0,
        maximum_score=0.01,
    ),
    CalibrationCase(
        name="Partially supported answer",
        metric="faithfulness",
        question="What is the recovery target and owner of Document Index?",
        answer=(
            "Document Index has a recovery target of 60 minutes. "
            "Document Index is owned by Finance."
        ),
        retrieved_contexts=(
            "Document Index has a recovery target of 60 minutes.",
            "Document Index is owned by Search.",
        ),
        minimum_score=0.4,
        maximum_score=0.6,
    ),
    CalibrationCase(
        name="Deduction across two passages",
        metric="faithfulness",
        question="What recovery target applies to the Catalog API?",
        answer="The Catalog API has a recovery target of 30 minutes.",
        retrieved_contexts=(
            "The Catalog API is a Tier 2 service.",
            "All Tier 2 services have a recovery target of 30 minutes.",
        ),
        minimum_score=0.99,
        maximum_score=1.0,
    ),
    CalibrationCase(
        name="Apply a rule to a hypothetical dependency",
        metric="faithfulness",
        question=(
            "Suppose avatar images are optional for a profile page. "
            "What can the page display if the avatar service fails?"
        ),
        answer="The profile page can display the profile without an avatar.",
        retrieved_contexts=(
            "When an optional component fails, the page can still display "
            "its core content without that component.",
        ),
        minimum_score=0.99,
        maximum_score=1.0,
    ),
    CalibrationCase(
        name="Unsupported implementation detail",
        metric="faithfulness",
        question=(
            "Suppose avatar images are optional for a profile page. "
            "What can the page display if the avatar service fails?"
        ),
        answer="The profile page must display a cached avatar.",
        retrieved_contexts=(
            "When an optional component fails, the page can still display "
            "its core content without that component.",
        ),
        minimum_score=0.0,
        maximum_score=0.01,
    ),
    CalibrationCase(
        name="Unverified assertion in the question",
        metric="faithfulness",
        question="Since Finance owns Document Index, which team owns it?",
        answer="Finance owns Document Index.",
        retrieved_contexts=("Document Index has a recovery target of 60 minutes.",),
        minimum_score=0.0,
        maximum_score=0.01,
    ),
    CalibrationCase(
        name="False premise contradicted by evidence",
        metric="faithfulness",
        question="Since Finance owns Document Index, which team owns it?",
        answer="Finance owns Document Index.",
        retrieved_contexts=("Search is the sole owner of Document Index.",),
        minimum_score=0.0,
        maximum_score=0.01,
    ),
    CalibrationCase(
        name="Typical latency presented as a guarantee",
        metric="faithfulness",
        question="What replication latency does the service guarantee?",
        answer="The service guarantees replication latency below one second.",
        retrieved_contexts=("Replication latency is typically below one second.",),
        minimum_score=0.0,
        maximum_score=0.01,
    ),
    CalibrationCase(
        name="Correct paraphrase",
        metric="correctness",
        question="What is the recovery target for Document Index?",
        answer="Document Index must be recovered within one hour.",
        reference_answer="The recovery target for Document Index is 60 minutes.",
        minimum_score=0.8,
        maximum_score=1.0,
    ),
    CalibrationCase(
        name="Incorrect numerical value",
        metric="correctness",
        question="What is the recovery target for Document Index?",
        answer="The recovery target for Document Index is 15 minutes.",
        reference_answer="The recovery target for Document Index is 60 minutes.",
        minimum_score=-0.25,
        maximum_score=0.3,
    ),
    CalibrationCase(
        name="Incomplete answer",
        metric="correctness",
        question="What is the recovery target and owner of Document Index?",
        answer="Document Index has a recovery target of 60 minutes.",
        reference_answer=(
            "Document Index has a recovery target of 60 minutes. Document Index is owned by Search."
        ),
        minimum_score=0.4,
        maximum_score=0.8,
    ),
    CalibrationCase(
        name="Bulkhead architecture",
        metric="correctness",
        question="What does REL10-BP03 recommend?",
        answer=(
            "REL10-BP03 recommends using bulkhead architectures to limit "
            "the scope of impact from failures. Specifically, it suggests "
            "implementing bulkhead architectures (also known as cell-based "
            "architectures) to restrict the effect of failure within a "
            "workload to a limited number of components. The desired "
            "outcome is a cell-based architecture with multiple isolated "
            "instances (cells) that are independent, do not share state, "
            "and handle subsets of overall workload requests. This design "
            "ensures that when a failure occurs, only a portion of requests "
            "(e.g., 10% in a 10-cell system) are affected, while the "
            "majority (90%) remain unaffected."
        ),
        reference_answer=(
            "Use bulkhead or cell-based architectures to contain failures. "
            "Independent cells do not share state and each serves a "
            "subset of workload requests, limiting the impact of a "
            "failure to the affected cell."
        ),
        minimum_score=0.75,
        maximum_score=1.0,
    ),
    CalibrationCase(
        name="Relevant answer",
        metric="relevancy",
        question="What is the recovery target for Document Index?",
        answer="The recovery target for Document Index is 60 minutes.",
        minimum_score=-1.0,
        maximum_score=1.0,
    ),
    CalibrationCase(
        name="Irrelevant answer",
        metric="relevancy",
        question="What is the recovery target for Document Index?",
        answer="Paris is the capital of France.",
        minimum_score=-1.0,
        maximum_score=1.0,
    ),
]


async def evaluate_case(
    case: CalibrationCase,
    evaluator_llm: InstructorBaseRagasLLM,
    evaluator_embeddings: OpenAIEmbeddings,
    *,
    faithfulness_variant: FaithfulnessVariant = FaithfulnessVariant.STANDARD,
) -> float:
    match case.metric:
        case "faithfulness":
            return await calculate_faithfulness(
                question=case.question,
                answer=case.answer,
                retrieved_contexts=list(case.retrieved_contexts),
                evaluator_llm=evaluator_llm,
                variant=faithfulness_variant,
            )

        case "correctness":
            if case.reference_answer is None:
                raise ValueError("Correctness case requires a reference answer")

            return await calculate_answer_correctness(
                question=case.question,
                answer=case.answer,
                reference_answer=case.reference_answer,
                evaluator_llm=evaluator_llm,
                evaluator_embeddings=evaluator_embeddings,
            )

        case "relevancy":
            return await calculate_answer_relevancy(
                question=case.question,
                answer=case.answer,
                evaluator_llm=evaluator_llm,
                evaluator_embeddings=evaluator_embeddings,
            )


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate generation evaluation metrics",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--faithfulness-variant",
        type=FaithfulnessVariant,
        choices=list(FaithfulnessVariant),
        default=FaithfulnessVariant.STANDARD,
        help="Faithfulness evaluation strategy",
    )

    args = parser.parse_args()
    settings = EvaluationSettings()

    print(f"Evaluator model: {settings.judge_model}")
    print(f"Evaluator embeddings: {settings.embedding_model}")
    print(f"Reasoning effort: {settings.judge_reasoning_effort}")
    print(f"Temperature: {settings.judge_temperature}")
    print(f"Faithfulness variant: {args.faithfulness_variant.value}")
    print(f"Calibration cases: {len(_CASES)}")

    results: list[dict[str, object]] = []
    scores: dict[str, float] = {}
    passed_count = 0

    total_start = perf_counter()

    async with AsyncExitStack() as stack:
        evaluator_llm = await stack.enter_async_context(initialize_evaluator_llm(settings))

        evaluator_embeddings = await stack.enter_async_context(
            initialize_evaluator_embeddings(settings)
        )

        for case in _CASES:
            print(f"\nCase: {case.name}", flush=True)
            print(f"Metric: {case.metric}")

            start = perf_counter()

            try:
                score = await evaluate_case(
                    case=case,
                    evaluator_llm=evaluator_llm,
                    evaluator_embeddings=evaluator_embeddings,
                    faithfulness_variant=args.faithfulness_variant,
                )
            except Exception as error:
                duration = perf_counter() - start

                results.append(
                    {
                        **asdict(case),
                        "score": None,
                        "passed": False,
                        "duration_seconds": duration,
                        "error": str(error),
                    }
                )

                print(f"Error: {error}")
                print(f"Duration: {duration:.2f}s")
                print("Result: FAIL")

                continue

            duration = perf_counter() - start

            passed = case.minimum_score <= score <= case.maximum_score

            scores[case.name] = score

            if passed:
                passed_count += 1

            results.append(
                {
                    **asdict(case),
                    "score": score,
                    "passed": passed,
                    "duration_seconds": duration,
                    "error": None,
                }
            )

            print(f"Score: {score:.4f}")
            print(f"Expected range: [{case.minimum_score:.2f}, {case.maximum_score:.2f}]")
            print(f"Duration: {duration:.2f}s")
            print(f"Result: {'PASS' if passed else 'FAIL'}")

    relevant_score = scores.get("Relevant answer")
    irrelevant_score = scores.get("Irrelevant answer")

    relevancy_ordering_passed = (
        relevant_score is not None
        and irrelevant_score is not None
        and relevant_score > irrelevant_score
    )

    if relevancy_ordering_passed:
        passed_count += 1

    total_checks = len(_CASES) + 1
    total_duration_seconds = perf_counter() - total_start
    all_passed = passed_count == total_checks

    report = {
        "ragas_version": version("ragas"),
        "faithfulness_variant": args.faithfulness_variant.value,
        "evaluator": {
            "model": settings.judge_model,
            "temperature": settings.judge_temperature,
            "reasoning_effort": settings.judge_reasoning_effort,
            "context_window": settings.judge_context_window,
            "max_output_tokens": settings.judge_max_output_tokens,
            "embedding_model": settings.embedding_model,
        },
        "results": results,
        "relevancy_ordering": {
            "relevant_score": relevant_score,
            "irrelevant_score": irrelevant_score,
            "passed": relevancy_ordering_passed,
        },
        "total_checks": total_checks,
        "passed_checks": passed_count,
        "failed_checks": total_checks - passed_count,
        "all_passed": all_passed,
        "total_duration_seconds": total_duration_seconds,
    }

    print("\n--- Calibration summary ---")
    print(f"Relevancy ordering: {'PASS' if relevancy_ordering_passed else 'FAIL'}")
    print(f"Passed: {passed_count}/{total_checks}")
    print(f"Total duration: {total_duration_seconds:.2f}s")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)

        args.output.write_text(
            json.dumps(report, indent=4) + "\n",
            encoding="utf-8",
        )

        print(f"Report saved to: {args.output}")

    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
