import time
from collections.abc import Awaitable, Callable
from functools import partial

from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import InstructorBaseRagasLLM

from evaluation.metrics.generation import (
    calculate_abstention_accuracy,
    calculate_answer_correctness,
    calculate_answer_relevancy,
    calculate_faithfulness,
)
from evaluation.metrics.retrieval import (
    calculate_context_precision,
    calculate_context_recall,
    calculate_page_precision,
    calculate_page_recall,
    calculate_reciprocal_rank,
    get_reference_page_ids,
    get_retrieved_page_ids,
)
from evaluation.models import (
    EvaluationSample,
    FaithfulnessVariant,
    GenerationEvaluationResult,
    RetrievalEvaluationResult,
)
from evidence_lens.generation.context import format_passage
from evidence_lens.models import RetrievalOptions
from evidence_lens.pipeline import RAGPipeline
from evidence_lens.retrieval.protocols import Retriever


async def evaluate_retrieval_sample(
    sample: EvaluationSample,
    retriever: Retriever,
    options: RetrievalOptions,
    evaluator_llm: InstructorBaseRagasLLM | None = None,
) -> RetrievalEvaluationResult:
    if not sample.reference_evidence:
        raise ValueError(f"Sample {sample.id} has no reference evidence")

    start = time.perf_counter()
    search_results = retriever.retrieve(query=sample.question, options=options)
    retrieval_duration_seconds = time.perf_counter() - start

    reference_page_ids = get_reference_page_ids(
        reference_evidence=sample.reference_evidence,
    )
    retrieved_page_ids = get_retrieved_page_ids(
        search_results=search_results,
    )

    page_precision = await calculate_page_precision(
        retrieved_page_ids=retrieved_page_ids,
        reference_page_ids=reference_page_ids,
    )

    page_recall = await calculate_page_recall(
        retrieved_page_ids=retrieved_page_ids,
        reference_page_ids=reference_page_ids,
    )

    reciprocal_rank = calculate_reciprocal_rank(
        search_results=search_results,
        reference_page_ids=reference_page_ids,
    )

    context_precision: float | None = None
    context_recall: float | None = None

    if evaluator_llm is not None:
        if sample.reference_answer is None:
            raise ValueError(f"Sample {sample.id} has no reference answer")

        retrieved_contexts = [result.chunk.contextualized_text for result in search_results]

        context_precision = await calculate_context_precision(
            question=sample.question,
            retrieved_contexts=retrieved_contexts,
            reference_answer=sample.reference_answer,
            evaluator_llm=evaluator_llm,
        )

        context_recall = await calculate_context_recall(
            question=sample.question,
            retrieved_contexts=retrieved_contexts,
            reference_answer=sample.reference_answer,
            evaluator_llm=evaluator_llm,
        )

    return RetrievalEvaluationResult(
        sample_id=sample.id,
        category=sample.category,
        page_precision=page_precision,
        page_recall=page_recall,
        reciprocal_rank=reciprocal_rank,
        retrieval_duration_seconds=retrieval_duration_seconds,
        context_precision=context_precision,
        context_recall=context_recall,
    )


async def evaluate_retrieval_dataset(
    samples: list[EvaluationSample],
    retriever: Retriever,
    options: RetrievalOptions,
    evaluator_llm: InstructorBaseRagasLLM | None = None,
    *,
    completed_results: list[RetrievalEvaluationResult] | None = None,
    on_progress: Callable[[list[RetrievalEvaluationResult]], None] | None = None,
) -> list[RetrievalEvaluationResult]:
    evaluate_sample = partial(
        evaluate_retrieval_sample,
        retriever=retriever,
        options=options,
        evaluator_llm=evaluator_llm,
    )
    return await _evaluate_dataset(
        samples=[sample for sample in samples if sample.reference_evidence],
        evaluate_sample=evaluate_sample,
        completed_results=completed_results,
        on_progress=on_progress,
    )


async def evaluate_generation_sample(
    sample: EvaluationSample,
    rag_pipeline: RAGPipeline,
    options: RetrievalOptions,
    evaluator_llm: InstructorBaseRagasLLM,
    evaluator_embeddings: OpenAIEmbeddings,
    *,
    faithfulness_variant: FaithfulnessVariant = FaithfulnessVariant.STANDARD,
) -> GenerationEvaluationResult:
    start = time.perf_counter()
    execution = rag_pipeline.execute(
        question=sample.question,
        options=options,
    )
    rag_duration_seconds = time.perf_counter() - start

    answerable = sample.reference_answer is not None
    abstained, answer = execution.result.abstained, execution.result.answer
    faithfulness: float | None = None
    answer_correctness: float | None = None
    answer_relevancy: float | None = None
    abstention_accuracy = calculate_abstention_accuracy(
        reference_answer=sample.reference_answer, abstained=abstained
    )

    if not abstained:
        retrieved_contexts = [format_passage(passage) for passage in execution.context.passages]
        faithfulness = await calculate_faithfulness(
            question=sample.question,
            answer=answer,
            retrieved_contexts=retrieved_contexts,
            evaluator_llm=evaluator_llm,
            variant=faithfulness_variant,
        )
        answer_relevancy = await calculate_answer_relevancy(
            question=sample.question,
            answer=answer,
            evaluator_llm=evaluator_llm,
            evaluator_embeddings=evaluator_embeddings,
        )

        if sample.reference_answer is not None:
            answer_correctness = await calculate_answer_correctness(
                question=sample.question,
                answer=answer,
                reference_answer=sample.reference_answer,
                evaluator_llm=evaluator_llm,
                evaluator_embeddings=evaluator_embeddings,
            )

    return GenerationEvaluationResult(
        sample_id=sample.id,
        category=sample.category,
        answer=answer,
        answerable=answerable,
        abstained=abstained,
        faithfulness=faithfulness,
        answer_correctness=answer_correctness,
        answer_relevancy=answer_relevancy,
        abstention_accuracy=abstention_accuracy,
        rag_duration_seconds=rag_duration_seconds,
    )


async def evaluate_generation_dataset(
    samples: list[EvaluationSample],
    rag_pipeline: RAGPipeline,
    options: RetrievalOptions,
    evaluator_llm: InstructorBaseRagasLLM,
    evaluator_embeddings: OpenAIEmbeddings,
    *,
    completed_results: list[GenerationEvaluationResult] | None = None,
    on_progress: Callable[[list[GenerationEvaluationResult]], None] | None = None,
    faithfulness_variant: FaithfulnessVariant = FaithfulnessVariant.STANDARD,
) -> list[GenerationEvaluationResult]:
    evaluate_sample = partial(
        evaluate_generation_sample,
        rag_pipeline=rag_pipeline,
        options=options,
        evaluator_llm=evaluator_llm,
        evaluator_embeddings=evaluator_embeddings,
        faithfulness_variant=faithfulness_variant,
    )
    return await _evaluate_dataset(
        samples=samples,
        evaluate_sample=evaluate_sample,
        completed_results=completed_results,
        on_progress=on_progress,
    )


async def _evaluate_dataset[ResultT: (RetrievalEvaluationResult, GenerationEvaluationResult)](
    samples: list[EvaluationSample],
    evaluate_sample: Callable[[EvaluationSample], Awaitable[ResultT]],
    completed_results: list[ResultT] | None = None,
    on_progress: Callable[[list[ResultT]], None] | None = None,
) -> list[ResultT]:
    sample_ids = {sample.id for sample in samples}
    results_by_id: dict[str, ResultT] = {}

    for result in completed_results or []:
        if result.sample_id not in sample_ids:
            raise ValueError(
                f"Completed result {result.sample_id!r} does not belong to the evaluated samples"
            )

        if result.sample_id in results_by_id:
            raise ValueError(f"Duplicate completed result for sample_id {result.sample_id!r}")

        results_by_id[result.sample_id] = result

    for sample in samples:
        if sample.id in results_by_id:
            continue

        result = await evaluate_sample(sample)

        if result.sample_id != sample.id:
            raise ValueError(
                f"Expected result for sample_id {sample.id!r}, got {result.sample_id!r}"
            )

        results_by_id[sample.id] = result

        if on_progress is not None:
            on_progress([results_by_id[item.id] for item in samples if item.id in results_by_id])

    return [results_by_id[sample.id] for sample in samples]
