from langchain_ollama import ChatOllama

from evidence_lens.generation.prompts import build_prompt
from evidence_lens.generation.tokenizer import TokenCounter
from evidence_lens.models import GeneratedAnswer, RetrievedContext


class AnswerGenerator:
    def __init__(
        self,
        token_counter: TokenCounter,
        *,
        model: str,
        base_url: str,
        context_window: int,
        max_output_tokens: int,
        temperature: float,
        reasoning: bool,
    ) -> None:
        if context_window <= 0:
            raise ValueError("Context window must be at least 1")

        if max_output_tokens <= 0:
            raise ValueError("Maximum output tokens must be at least 1")

        if max_output_tokens >= context_window:
            raise ValueError("Maximum output tokens must be smaller than the context window")

        if temperature < 0:
            raise ValueError("Temperature cannot be negative")

        self._max_input_tokens = context_window - max_output_tokens
        self._token_counter = token_counter

        llm = ChatOllama(
            model=model,
            base_url=base_url,
            num_ctx=context_window,
            num_predict=max_output_tokens,
            temperature=temperature,
            reasoning=reasoning,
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
