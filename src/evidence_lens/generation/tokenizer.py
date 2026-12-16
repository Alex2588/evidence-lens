from langchain_core.messages import BaseMessage, convert_to_openai_messages
from transformers import AutoTokenizer

from evidence_lens.config import get_settings


class TokenCounter:
    def __init__(self) -> None:
        settings = get_settings()
        self._tokenizer = AutoTokenizer.from_pretrained(settings.llm_tokenizer)

    def count_text(self, text: str) -> int:
        return len(
            self._tokenizer.encode(
                text,
                add_special_tokens=False,
                truncation=False,
            )
        )

    def count_messages(self, messages: list[BaseMessage]) -> int:
        chat_messages = convert_to_openai_messages(messages)

        text = self._tokenizer.apply_chat_template(
            chat_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        if not isinstance(text, str):
            raise RuntimeError(f"Expected str, got {type(text).__name__}")

        return self.count_text(text)
