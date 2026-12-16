from langchain_ollama import ChatOllama

from evidence_lens.config import get_settings
from evidence_lens.generation.prompts import build_prompt
from evidence_lens.generation.tokenizer import TokenCounter
from evidence_lens.models import GeneratedAnswer, RetrievedContext


class AnswerGenerator:
    def __init__(self, token_counter: TokenCounter) -> None:
        settings = get_settings()
        self._max_input_tokens = settings.llm_context_window - settings.llm_max_output_tokens
        self._token_counter = token_counter
        llm = ChatOllama(
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            num_ctx=settings.llm_context_window,
            num_predict=settings.llm_max_output_tokens,
            temperature=settings.llm_temperature,
            reasoning=False,
        )
        self._llm = llm.with_structured_output(
            GeneratedAnswer, method="json_schema", include_raw=False
        )

    def generate(self, question: str, context: RetrievedContext) -> GeneratedAnswer:
        if not question.strip():
            raise ValueError("Question cannot be empty")

        if not context.passages:
            raise ValueError("Retrieved context cannot be empty")

        messages = build_prompt(
            question=question,
            context=context,
        )
        prompt_tokens = self._token_counter.count_messages(messages=messages)

        if prompt_tokens > self._max_input_tokens:
            raise ValueError(
                f"Prompt exceeds token budget: {prompt_tokens} tokens, "
                f"maximum {self._max_input_tokens}"
            )
        response = self._llm.invoke(messages)

        if not isinstance(response, GeneratedAnswer):
            raise RuntimeError(f"Expected GeneratedAnswer, got {type(response).__name__}")

        return response
