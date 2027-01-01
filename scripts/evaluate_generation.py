import argparse
import asyncio
import json
from contextlib import AsyncExitStack
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from pydantic import JsonValue

from evaluation.aggregation import (
    summarize_generation_results,
    summarize_generation_results_by_category,
)
from evaluation.checkpoint import (
    calculate_dataset_sha256,
    prepare_checkpoint,
    save_checkpoint,
)
from evaluation.config import EvaluationSettings
from evaluation.dataset import load_dataset
from evaluation.embeddings import initialize_evaluator_embeddings
from evaluation.llm import initialize_evaluator_llm
from evaluation.models import (
    EvaluationCheckpoint,
    EvaluationRunIdentity,
    FaithfulnessVariant,
    GenerationEvaluationResult,
)
from evaluation.runner import evaluate_generation_dataset
from evidence_lens.bootstrap import bootstrap
from evidence_lens.config import get_settings
from evidence_lens.models import RetrievalOptions

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_DATASET = _PROJECT_ROOT / "evaluation/datasets/aws-reliability/v2/dev.jsonl"
_CORPUS_MANIFEST = _PROJECT_ROOT / "evaluation/corpus.json"


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate RAG generation quality",
    )

    parser.add_argument("--dataset", type=Path, default=_DEFAULT_DATASET)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--faithfulness-variant",
        type=FaithfulnessVariant,
        choices=list(FaithfulnessVariant),
        default=FaithfulnessVariant.STANDARD,
        help="Faithfulness evaluation strategy",
    )

    args = parser.parse_args()

    if args.k <= 0:
        parser.error("--k must be at least 1")

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be at least 1")

    if args.resume and args.checkpoint is None:
        parser.error("--resume requires --checkpoint")

    if (
        args.checkpoint is not None
        and args.output is not None
        and args.checkpoint.resolve() == args.output.resolve()
    ):
        parser.error("--checkpoint and --output must use different files")

    samples = load_dataset(args.dataset)
    total_samples = len(samples)

    if args.limit is not None:
        samples = samples[: args.limit]

    settings = get_settings()
    evaluation_settings = EvaluationSettings()

    options = RetrievalOptions(limit=args.k)

    configuration: dict[str, JsonValue] = {
        "corpus_manifest_sha256": calculate_dataset_sha256(_CORPUS_MANIFEST),
        "ragas_version": version("ragas"),
        "k": args.k,
        "sample_limit": args.limit,
        "reasoning_effort": evaluation_settings.judge_reasoning_effort,
        "faithfulness_variant": args.faithfulness_variant.value,
        "generator": {
            "model": settings.llm_model,
            "base_url": settings.ollama_base_url,
            "tokenizer": settings.llm_tokenizer,
            "temperature": settings.llm_temperature,
            "context_window": settings.llm_context_window,
            "max_output_tokens": settings.llm_max_output_tokens,
            "context_max_tokens": settings.context_max_tokens,
            "reasoning": settings.llm_reasoning,
        },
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
        "evaluator": {
            "model": evaluation_settings.judge_model,
            "base_url": evaluation_settings.judge_base_url,
            "temperature": evaluation_settings.judge_temperature,
            "context_window": evaluation_settings.judge_context_window,
            "max_output_tokens": evaluation_settings.judge_max_output_tokens,
            "embedding_model": evaluation_settings.embedding_model,
            "embedding_base_url": evaluation_settings.embedding_base_url,
        },
    }

    identity = EvaluationRunIdentity(
        evaluation_type="generation",
        dataset_sha256=calculate_dataset_sha256(args.dataset),
        sample_ids=[sample.id for sample in samples],
        configuration=configuration,
    )

    completed_results: list[GenerationEvaluationResult] = []
    checkpoint_type = EvaluationCheckpoint[GenerationEvaluationResult]

    checkpoint_path: Path | None = args.checkpoint

    if checkpoint_path is not None:
        checkpoint = prepare_checkpoint(
            file_path=checkpoint_path,
            checkpoint_type=checkpoint_type,
            identity=identity,
            resume=args.resume,
        )

        completed_results = checkpoint.results

    restored_sample_count = len(completed_results)

    print(f"Dataset: {args.dataset}")
    print(f"Total samples: {total_samples}")
    print(f"Selected samples: {len(samples)}")
    print(f"Retrieval limit: {args.k}")
    print(f"Generator: {settings.llm_model}")
    print(f"Evaluator: {evaluation_settings.judge_model}")
    print(f"Evaluator embeddings: {evaluation_settings.embedding_model}")
    print(f"Faithfulness variant: {args.faithfulness_variant.value}")

    if checkpoint_path is not None:
        print(f"Checkpoint: {checkpoint_path}")
        print(f"Restored samples: {restored_sample_count}")

    def on_progress(
        results: list[GenerationEvaluationResult],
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
            f"Progress: {len(results)}/{len(samples)}",
            flush=True,
        )

    start = perf_counter()

    if restored_sample_count == len(samples):
        print("Checkpoint is complete. No evaluation required.")

        results_by_id = {result.sample_id: result for result in completed_results}

        results = [results_by_id[sample.id] for sample in samples]
    else:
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
                completed_results=completed_results,
                on_progress=on_progress,
                faithfulness_variant=args.faithfulness_variant,
            )

    session_duration_seconds = perf_counter() - start

    overall = summarize_generation_results(results)
    by_category = summarize_generation_results_by_category(results)

    report = {
        "dataset": str(args.dataset),
        "dataset_sha256": identity.dataset_sha256,
        **configuration,
        "total_samples": total_samples,
        "selected_samples": len(samples),
        "evaluated_samples": len(results),
        "skipped_samples": total_samples - len(results),
        "restored_samples": restored_sample_count,
        "newly_evaluated_samples": len(results) - restored_sample_count,
        "evaluation_session_duration_seconds": session_duration_seconds,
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
