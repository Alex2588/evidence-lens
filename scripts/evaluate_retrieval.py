import argparse
import asyncio
import json
from contextlib import AsyncExitStack
from importlib.metadata import version
from pathlib import Path

from pydantic import JsonValue

from evaluation.aggregation import (
    summarize_retrieval_results,
    summarize_retrieval_results_by_category,
)
from evaluation.checkpoint import (
    calculate_dataset_sha256,
    prepare_checkpoint,
    save_checkpoint,
)
from evaluation.config import EvaluationSettings
from evaluation.dataset import load_dataset
from evaluation.llm import initialize_evaluator_llm
from evaluation.models import (
    EvaluationCheckpoint,
    EvaluationRunIdentity,
    RetrievalEvaluationResult,
)
from evaluation.runner import evaluate_retrieval_dataset
from evidence_lens.bootstrap import bootstrap
from evidence_lens.config import get_settings
from evidence_lens.models import RetrievalOptions

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_DATASET = _PROJECT_ROOT / "evaluation/datasets/aws-reliability/v2/dev.jsonl"
_CORPUS_MANIFEST = _PROJECT_ROOT / "evaluation/corpus.json"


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
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k must be at least 1")

    if args.resume and args.checkpoint is None:
        parser.error("--resume requires --checkpoint")

    if (
        args.checkpoint is not None
        and args.output is not None
        and args.checkpoint.resolve() == args.output.resolve()
    ):
        parser.error("--checkpoint and --output must use different files")

    samples = load_dataset(args.dataset)
    eligible_samples = [sample for sample in samples if sample.reference_evidence]

    if not eligible_samples:
        raise ValueError("Dataset contains no samples eligible for retrieval evaluation")

    settings = get_settings()
    judge_settings = EvaluationSettings() if args.semantic else None

    options = RetrievalOptions(limit=args.k)

    configuration: dict[str, JsonValue] = {
        "corpus_manifest_sha256": calculate_dataset_sha256(_CORPUS_MANIFEST),
        "ragas_version": version("ragas"),
        "k": args.k,
        "semantic_evaluation": args.semantic,
        "retrieval": {
            "ollama_base_url": settings.ollama_base_url,
            "qdrant_url": settings.qdrant_url,
            "qdrant_collection": settings.qdrant_collection,
            "embedding_model": settings.embedding_model,
            "embedding_tokenizer": settings.embedding_tokenizer,
            "embedding_dimensions": settings.embedding_dimensions,
            "chunk_max_tokens": settings.chunk_max_tokens,
            "hybrid_prefetch_limit": settings.hybrid_prefetch_limit,
        },
        "evaluator": (
            judge_settings.model_dump(
                mode="json",
                include={
                    "judge_model",
                    "judge_base_url",
                    "judge_temperature",
                    "judge_reasoning_effort",
                    "judge_context_window",
                    "judge_max_output_tokens",
                },
            )
            if judge_settings is not None
            else None
        ),
    }

    identity = EvaluationRunIdentity(
        evaluation_type="retrieval",
        dataset_sha256=calculate_dataset_sha256(args.dataset),
        sample_ids=[sample.id for sample in eligible_samples],
        configuration=configuration,
    )

    completed_results: list[RetrievalEvaluationResult] = []
    checkpoint_type = EvaluationCheckpoint[RetrievalEvaluationResult]

    checkpoint_path: Path | None = args.checkpoint

    if checkpoint_path is not None:
        checkpoint = prepare_checkpoint(
            file_path=checkpoint_path,
            checkpoint_type=checkpoint_type,
            identity=identity,
            resume=args.resume,
        )

        completed_results = checkpoint.results

    print(f"Dataset: {args.dataset}")
    print(f"Total samples: {len(samples)}")
    print(f"Eligible samples: {len(eligible_samples)}")
    print(f"Retrieval limit: {args.k}")
    print(f"Semantic evaluation: {args.semantic}")

    if judge_settings is not None:
        print(f"Evaluator model: {judge_settings.judge_model}")

    if checkpoint_path is not None:
        print(f"Checkpoint: {checkpoint_path}")
        print(f"Restored samples: {len(completed_results)}")

    def on_progress(
        results: list[RetrievalEvaluationResult],
    ) -> None:
        if checkpoint_path is not None:
            updated_checkpoint = checkpoint_type(
                identity=identity,
                results=results,
            )

            save_checkpoint(
                file_path=checkpoint_path,
                checkpoint=updated_checkpoint,
            )

        print(
            f"Progress: {len(results)}/{len(eligible_samples)}",
            flush=True,
        )

    if len(completed_results) == len(eligible_samples):
        print("Checkpoint is complete. No evaluation required.")

        results_by_id = {result.sample_id: result for result in completed_results}

        results = [results_by_id[sample.id] for sample in eligible_samples]
    else:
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
                completed_results=completed_results,
                on_progress=on_progress,
            )

    overall = summarize_retrieval_results(results)
    by_category = summarize_retrieval_results_by_category(results)

    report = {
        "dataset": str(args.dataset),
        "dataset_sha256": identity.dataset_sha256,
        **configuration,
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
