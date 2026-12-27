from dataclasses import dataclass

from evidence_lens.generation.citations import resolve_citations
from evidence_lens.generation.context import ContextBuilder
from evidence_lens.generation.generator import AnswerGenerator
from evidence_lens.generation.validation import validate_answer
from evidence_lens.models import AnswerResult, RetrievalOptions, RetrievedContext
from evidence_lens.retrieval.protocols import Retriever


@dataclass(frozen=True)
class RAGExecutionResult:
    """The final answer and the retrieved context used for its generation."""

    result: AnswerResult
    context: RetrievedContext


class RAGPipeline:
    def __init__(
        self,
        retriever: Retriever,
        context_builder: ContextBuilder,
        answer_generator: AnswerGenerator,
    ) -> None:
        self._retriever = retriever
        self._context_builder = context_builder
        self._answer_generator = answer_generator

    def answer(
        self,
        question: str,
        options: RetrievalOptions,
    ) -> AnswerResult:
        return self.execute(question=question, options=options).result

    def execute(
        self,
        question: str,
        options: RetrievalOptions,
    ) -> RAGExecutionResult:
        search_results = self._retriever.retrieve(query=question, options=options)
        context = self._context_builder.build(search_results=search_results)

        if not context.passages:
            return RAGExecutionResult(
                result=AnswerResult(
                    answer="The available context is insufficient to answer the question.",
                    citations=[],
                    abstained=True,
                ),
                context=context,
            )

        generated_answer = self._answer_generator.generate(question=question, context=context)
        validate_answer(generated_answer=generated_answer, context=context)
        citations = resolve_citations(passage_ids=generated_answer.passage_ids, context=context)

        return RAGExecutionResult(
            result=AnswerResult(
                answer=generated_answer.answer,
                citations=citations,
                abstained=generated_answer.abstained,
            ),
            context=context,
        )
