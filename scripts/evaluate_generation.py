import argparse
import asyncio
import json
from contextlib import AsyncExitStack
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from evaluation.aggregation import (
    summarize_generation_results,
    summarize_generation_results_by_category,
)
from evaluation.config import EvaluationSettings
from evaluation.dataset import load_dataset
from evaluation.embeddings import initialize_evaluator_embeddings
from evaluation.llm import initialize_evaluator_llm
from evaluation.runner import evaluate_generation_dataset
from evidence_lens.bootstrap import bootstrap
from evidence_lens.config import get_settings
from evidence_lens.models import RetrievalOptions

_DEFAULT_DATASET = Path("evaluation/datasets/aws-reliability/v1/dev.jsonl")


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate RAG generation quality",
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=_DEFAULT_DATASET,
    )

    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)

    args = parser.parse_args()

    if args.k <= 0:
        parser.error("--k must be at least 1")

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be at least 1")

    samples = load_dataset(args.dataset)
    total_samples = len(samples)

    if args.limit is not None:
        samples = samples[: args.limit]

    settings = get_settings()
    evaluation_settings = EvaluationSettings()

    options = RetrievalOptions(limit=args.k)

    print(f"Dataset: {args.dataset}")
    print(f"Total samples: {total_samples}")
    print(f"Selected samples: {len(samples)}")
    print(f"Retrieval limit: {args.k}")
    print(f"Generator: {settings.llm_model}")
    print(f"Evaluator: {evaluation_settings.judge_model}")
    print(f"Evaluator embeddings: {evaluation_settings.embedding_model}")

    start = perf_counter()

    async with AsyncExitStack() as stack:
        services = stack.enter_context(bootstrap())

        evaluator_llm = await stack.enter_async_context(
            initialize_evaluator_llm(evaluation_settings)
        )

        evaluator_embeddings = await stack.enter_async_context(
            initialize_evaluator_embeddings(evaluation_settings)
        )

        results = await evaluate_generation_dataset(
            samples=samples,
            rag_pipeline=services.rag,
            options=options,
            evaluator_llm=evaluator_llm,
            evaluator_embeddings=evaluator_embeddings,
        )

    total_duration_seconds = perf_counter() - start

    overall = summarize_generation_results(results)
    by_category = summarize_generation_results_by_category(results)

    report = {
        "dataset": str(args.dataset),
        "k": args.k,
        "sample_limit": args.limit,
        "total_samples": total_samples,
        "evaluated_samples": len(results),
        "skipped_samples": total_samples - len(results),
        "ragas_version": version("ragas"),
        "reasoning_effort": evaluation_settings.judge_reasoning_effort,
        "generator": {
            "model": settings.llm_model,
            "temperature": settings.llm_temperature,
            "context_window": settings.llm_context_window,
            "max_output_tokens": settings.llm_max_output_tokens,
            "context_max_tokens": settings.context_max_tokens,
        },
        "retrieval": {
            "embedding_model": settings.embedding_model,
            "embedding_dimensions": settings.embedding_dimensions,
            "chunk_max_tokens": settings.chunk_max_tokens,
            "hybrid_prefetch_limit": settings.hybrid_prefetch_limit,
        },
        "evaluator": {
            "model": evaluation_settings.judge_model,
            "temperature": evaluation_settings.judge_temperature,
            "context_window": evaluation_settings.judge_context_window,
            "max_output_tokens": evaluation_settings.judge_max_output_tokens,
            "embedding_model": evaluation_settings.embedding_model,
        },
        "total_duration_seconds": total_duration_seconds,
        "overall": overall.model_dump(mode="json"),
        "by_category": {
            category.value: summary.model_dump(mode="json")
            for category, summary in by_category.items()
        },
    }

    print("\n--- Generation evaluation summary ---")
    print(json.dumps(report, indent=4))

    if args.output is not None:
        detailed_report = {
            **report,
            "results": [result.model_dump(mode="json") for result in results],
        }

        args.output.parent.mkdir(parents=True, exist_ok=True)

        args.output.write_text(
            json.dumps(detailed_report, indent=4) + "\n",
            encoding="utf-8",
        )

        print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
