from evidence_lens.generation.citations import resolve_citations
from evidence_lens.generation.context import ContextBuilder
from evidence_lens.generation.generator import AnswerGenerator
from evidence_lens.generation.validation import validate_answer
from evidence_lens.models import AnswerResult, RetrievalOptions
from evidence_lens.retrieval.protocols import Retriever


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
        search_results = self._retriever.retrieve(query=question, options=options)
        context = self._context_builder.build(search_results=search_results)

        if not context.passages:
            return AnswerResult(
                answer="The available context is insufficient to answer the question.",
                citations=[],
                abstained=True,
            )

        generated_answer = self._answer_generator.generate(question=question, context=context)
        validate_answer(generated_answer=generated_answer, context=context)
        citations = resolve_citations(passage_ids=generated_answer.passage_ids, context=context)

        return AnswerResult(
            answer=generated_answer.answer,
            citations=citations,
            abstained=generated_answer.abstained,
        )
