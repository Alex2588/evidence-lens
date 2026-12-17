from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from evidence_lens.generation.tokenizer import TokenCounter

_MODULE = "evidence_lens.generation.tokenizer"
_TOKENIZER_NAME = "test-tokenizer"


@pytest.fixture
def tokenizer():
    with patch(f"{_MODULE}.AutoTokenizer") as mock:
        yield mock.from_pretrained.return_value


@pytest.fixture
def token_counter(tokenizer):
    return TokenCounter(tokenizer_name=_TOKENIZER_NAME)


def test_token_counter_initializes_tokenizer_once():
    with patch(f"{_MODULE}.AutoTokenizer") as mock_tokenizer:
        tokenizer = mock_tokenizer.from_pretrained.return_value
        tokenizer.encode.return_value = [1, 2, 3]

        counter = TokenCounter(tokenizer_name=_TOKENIZER_NAME)

        counter.count_text("First text")
        counter.count_text("Second text")

    mock_tokenizer.from_pretrained.assert_called_once_with(_TOKENIZER_NAME)


def test_count_text_returns_token_count(token_counter, tokenizer):
    tokenizer.encode.return_value = [101, 102, 103, 104]

    result = token_counter.count_text("Recovery target")

    assert result == 4
    tokenizer.encode.assert_called_once_with(
        "Recovery target",
        add_special_tokens=False,
        truncation=False,
    )


def test_count_text_handles_empty_string(token_counter, tokenizer):
    tokenizer.encode.return_value = []

    result = token_counter.count_text("")

    assert result == 0
    tokenizer.encode.assert_called_once_with(
        "",
        add_special_tokens=False,
        truncation=False,
    )


def test_count_messages_converts_message_roles(token_counter, tokenizer):
    messages = [
        SystemMessage(content="You are EvidenceLens."),
        HumanMessage(content="What is the recovery target?"),
    ]

    tokenizer.apply_chat_template.return_value = "formatted prompt"
    tokenizer.encode.return_value = [1, 2, 3]

    token_counter.count_messages(messages)

    tokenizer.apply_chat_template.assert_called_once_with(
        [
            {
                "role": "system",
                "content": "You are EvidenceLens.",
            },
            {
                "role": "user",
                "content": "What is the recovery target?",
            },
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def test_count_messages_supports_assistant_messages(token_counter, tokenizer):
    messages = [
        SystemMessage(content="You are EvidenceLens."),
        HumanMessage(content="What is the recovery target?"),
        AIMessage(content="60 minutes."),
        HumanMessage(content="Who owns the service?"),
    ]

    tokenizer.apply_chat_template.return_value = "formatted prompt"
    tokenizer.encode.return_value = [1, 2, 3]

    token_counter.count_messages(messages)

    tokenizer.apply_chat_template.assert_called_once_with(
        [
            {"role": "system", "content": "You are EvidenceLens."},
            {"role": "user", "content": "What is the recovery target?"},
            {"role": "assistant", "content": "60 minutes."},
            {"role": "user", "content": "Who owns the service?"},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def test_count_messages_counts_formatted_prompt(token_counter, tokenizer):
    messages = [
        SystemMessage(content="System instructions"),
        HumanMessage(content="User question"),
    ]

    formatted_prompt = (
        "<|im_start|>system\n"
        "System instructions<|im_end|>\n"
        "<|im_start|>user\n"
        "User question<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n"
    )

    tokenizer.apply_chat_template.return_value = formatted_prompt
    tokenizer.encode.return_value = list(range(25))

    result = token_counter.count_messages(messages)

    assert result == 25
    tokenizer.encode.assert_called_once_with(
        formatted_prompt,
        add_special_tokens=False,
        truncation=False,
    )


def test_token_counter_propagates_initialization_error():
    with patch(f"{_MODULE}.AutoTokenizer") as mock_tokenizer:
        mock_tokenizer.from_pretrained.side_effect = OSError("Tokenizer unavailable")

        with pytest.raises(OSError, match="Tokenizer unavailable"):
            TokenCounter(tokenizer_name=_TOKENIZER_NAME)


def test_count_text_propagates_encoding_error(token_counter, tokenizer):
    tokenizer.encode.side_effect = RuntimeError("Encoding failed")

    with pytest.raises(RuntimeError, match="Encoding failed"):
        token_counter.count_text("Recovery target")


def test_count_messages_propagates_chat_template_error(token_counter, tokenizer):
    tokenizer.apply_chat_template.side_effect = ValueError("Chat template unavailable")

    with pytest.raises(ValueError, match="Chat template unavailable"):
        token_counter.count_messages([HumanMessage(content="Recovery target?")])

    tokenizer.encode.assert_not_called()


def test_count_messages_propagates_encoding_error(token_counter, tokenizer):
    tokenizer.apply_chat_template.return_value = "formatted prompt"
    tokenizer.encode.side_effect = RuntimeError("Encoding failed")

    with pytest.raises(RuntimeError, match="Encoding failed"):
        token_counter.count_messages([HumanMessage(content="Recovery target?")])


@pytest.mark.parametrize(
    "invalid_prompt",
    [
        None,
        [1, 2, 3],
        {"input_ids": [1, 2, 3]},
    ],
)
def test_count_messages_rejects_non_string_chat_template(
    token_counter,
    tokenizer,
    invalid_prompt,
):
    tokenizer.apply_chat_template.return_value = invalid_prompt

    with pytest.raises(RuntimeError, match="Expected str"):
        token_counter.count_messages([HumanMessage(content="Recovery target?")])

    tokenizer.encode.assert_not_called()
