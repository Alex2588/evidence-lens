import argparse
import asyncio
import json
from contextlib import AsyncExitStack
from pathlib import Path

from evaluation.aggregation import (
    summarize_retrieval_results,
    summarize_retrieval_results_by_category,
)
from evaluation.config import EvaluationSettings
from evaluation.dataset import load_dataset
from evaluation.llm import initialize_evaluator_llm
from evaluation.runner import evaluate_retrieval_dataset
from evidence_lens.bootstrap import bootstrap
from evidence_lens.models import RetrievalOptions

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_DATASET = _PROJECT_ROOT / "evaluation/datasets/aws-reliability/v1/dev.jsonl"


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval quality against a reference dataset"
    )
    parser.add_argument("--dataset", type=Path, default=_DEFAULT_DATASET)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--semantic",
        action="store_true",
        help="Include LLM-based Context Precision and Context Recall",
    )
    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k must be at least 1")

    samples = load_dataset(args.dataset)
    options = RetrievalOptions(limit=args.k)

    if not any(sample.reference_evidence for sample in samples):
        raise ValueError("Dataset contains no samples eligible for retrieval evaluation")

    judge_settings = EvaluationSettings() if args.semantic else None

    print(f"Dataset: {args.dataset}")
    print(f"Total samples: {len(samples)}")
    print(f"Retrieval limit: {args.k}")
    print(f"Semantic evaluation: {args.semantic}")

    if judge_settings is not None:
        print(f"Evaluator model: {judge_settings.judge_model}")

    async with AsyncExitStack() as stack:
        services = stack.enter_context(bootstrap())

        evaluator_llm = None

        if judge_settings is not None:
            evaluator_llm = await stack.enter_async_context(
                initialize_evaluator_llm(settings=judge_settings)
            )

        results = await evaluate_retrieval_dataset(
            samples=samples,
            retriever=services.retriever,
            options=options,
            evaluator_llm=evaluator_llm,
        )

    overall = summarize_retrieval_results(results)
    by_category = summarize_retrieval_results_by_category(results)

    report = {
        "dataset": str(args.dataset),
        "k": args.k,
        "semantic_evaluation": args.semantic,
        "evaluator": (
            judge_settings.model_dump(mode="json") if judge_settings is not None else None
        ),
        "total_samples": len(samples),
        "evaluated_samples": len(results),
        "skipped_samples": len(samples) - len(results),
        "overall": overall.model_dump(mode="json"),
        "by_category": {
            category.value: summary.model_dump(mode="json")
            for category, summary in by_category.items()
        },
    }

    print("\n--- Retrieval evaluation summary ---")
    print(json.dumps(report, indent=4))

    if args.output is not None:
        report_with_details = {
            **report,
            "results": [result.model_dump(mode="json") for result in results],
        }

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report_with_details, indent=4) + "\n",
            encoding="utf-8",
        )

        print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
