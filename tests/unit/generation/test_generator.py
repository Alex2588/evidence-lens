from unittest.mock import create_autospec, patch
from uuid import uuid4

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage

from evidence_lens.generation.generator import AnswerGenerator
from evidence_lens.generation.tokenizer import TokenCounter
from evidence_lens.models import (
    ContextPassage,
    DocumentChunk,
    GeneratedAnswer,
    RetrievedContext,
    SearchResult,
)

_MODULE = "evidence_lens.generation.generator"


@pytest.fixture
def generator_config():
    return {
        "model": "test-model",
        "base_url": "http://localhost:11434",
        "context_window": 1000,
        "max_output_tokens": 200,
        "temperature": 0.0,
        "reasoning": True,
    }


@pytest.fixture
def token_counter():
    counter = create_autospec(
        TokenCounter,
        instance=True,
        spec_set=True,
    )
    counter.count_messages.return_value = 300
    return counter


@pytest.fixture
def chat_ollama():
    with patch(f"{_MODULE}.ChatOllama", autospec=True) as mock:
        yield mock


@pytest.fixture
def structured_llm(chat_ollama):
    return chat_ollama.return_value.with_structured_output.return_value


@pytest.fixture
def generator(generator_config, token_counter, chat_ollama):
    return AnswerGenerator(token_counter=token_counter, **generator_config)


@pytest.fixture
def context():
    return RetrievedContext(
        passages=[
            ContextPassage(
                passage_id="P1",
                search_result=SearchResult(
                    chunk_id=uuid4(),
                    document_id=uuid4(),
                    score=0.9,
                    chunk=DocumentChunk(
                        text="The recovery target is 60 minutes.",
                        contextualized_text=(
                            "Recovery targets\nThe recovery target is 60 minutes."
                        ),
                        source="sample.pdf",
                        page_numbers=[1],
                        headings=["Recovery targets"],
                        chunk_index=0,
                    ),
                ),
            )
        ]
    )


@pytest.fixture
def generated_answer():
    return GeneratedAnswer(
        answer="The recovery target is 60 minutes.",
        passage_ids=["P1"],
        abstained=False,
    )


def test_generator_initializes_llm_with_supplied_configuration(
    generator, generator_config, chat_ollama
):
    chat_ollama.assert_called_once_with(
        model=generator_config["model"],
        base_url=generator_config["base_url"],
        num_ctx=generator_config["context_window"],
        num_predict=generator_config["max_output_tokens"],
        temperature=generator_config["temperature"],
        reasoning=True,
    )


def test_generator_configures_structured_output(generator, chat_ollama):
    chat_ollama.return_value.with_structured_output.assert_called_once_with(
        GeneratedAnswer,
        method="json_schema",
        include_raw=False,
    )


def test_generator_reuses_llm_across_requests(
    generator, context, chat_ollama, structured_llm, generated_answer
):
    structured_llm.invoke.return_value = generated_answer

    generator.generate("What is the recovery target?", context)
    generator.generate("How long is the recovery target?", context)

    assert chat_ollama.call_count == 1
    assert chat_ollama.return_value.with_structured_output.call_count == 1
    assert structured_llm.invoke.call_count == 2


@pytest.mark.parametrize("question", ["", " ", "\n\t"])
def test_generate_rejects_blank_question(
    generator, context, token_counter, structured_llm, question
):
    with pytest.raises(ValueError, match="Question cannot be empty"):
        generator.generate(question=question, context=context)

    token_counter.count_messages.assert_not_called()
    structured_llm.invoke.assert_not_called()


def test_generate_rejects_empty_context(generator, token_counter, structured_llm):
    with pytest.raises(ValueError, match="Retrieved context cannot be empty"):
        generator.generate(
            question="What is the recovery target?",
            context=RetrievedContext(passages=[]),
        )

    token_counter.count_messages.assert_not_called()
    structured_llm.invoke.assert_not_called()


def test_generate_accepts_exact_token_budget(
    generator, context, token_counter, structured_llm, generated_answer
):
    token_counter.count_messages.return_value = 800
    structured_llm.invoke.return_value = generated_answer

    result = generator.generate(
        question="What is the recovery target?",
        context=context,
    )

    assert result == generated_answer
    structured_llm.invoke.assert_called_once()


@pytest.mark.parametrize("prompt_tokens", [801, 1000, 2000])
def test_generate_rejects_prompt_exceeding_token_budget(
    generator, context, token_counter, structured_llm, prompt_tokens
):
    token_counter.count_messages.return_value = prompt_tokens

    with pytest.raises(
        ValueError,
        match=f"Prompt exceeds token budget: {prompt_tokens} tokens, maximum 800",
    ):
        generator.generate(
            question="What is the recovery target?",
            context=context,
        )

    structured_llm.invoke.assert_not_called()


def test_generate_returns_generated_answer(generator, context, structured_llm, generated_answer):
    structured_llm.invoke.return_value = generated_answer

    result = generator.generate(
        question="What is the recovery target?",
        context=context,
    )

    assert result is generated_answer
    structured_llm.invoke.assert_called_once()


def test_generate_counts_and_invokes_same_prompt(
    generator, context, token_counter, structured_llm, generated_answer
):
    structured_llm.invoke.return_value = generated_answer

    generator.generate(
        question="What is the recovery target?",
        context=context,
    )

    token_counter.count_messages.assert_called_once()
    structured_llm.invoke.assert_called_once()

    counted_messages = token_counter.count_messages.call_args.kwargs["messages"]
    invoked_messages = structured_llm.invoke.call_args.args[0]

    assert counted_messages == invoked_messages
    assert len(invoked_messages) == 2
    assert isinstance(invoked_messages[0], SystemMessage)
    assert isinstance(invoked_messages[1], HumanMessage)

    assert invoked_messages[1].content == (
        "<context>\n"
        "[P1]\n"
        "Recovery targets\n"
        "The recovery target is 60 minutes.\n"
        "</context>\n\n"
        "<question>\n"
        "What is the recovery target?\n"
        "</question>"
    )


def test_generate_returns_abstention(generator, context, structured_llm):
    abstention = GeneratedAnswer(
        answer="The supplied context does not specify the backup frequency.",
        passage_ids=[],
        abstained=True,
    )
    structured_llm.invoke.return_value = abstention

    result = generator.generate(
        question="What is the database backup frequency?",
        context=context,
    )

    assert result is abstention
    assert result.abstained is True
    assert result.passage_ids == []


@pytest.mark.parametrize(
    "response",
    [
        None,
        "The recovery target is 60 minutes.",
        {
            "answer": "The recovery target is 60 minutes.",
            "passage_ids": ["P1"],
            "abstained": False,
        },
    ],
)
def test_generate_rejects_unexpected_response_type(generator, context, structured_llm, response):
    structured_llm.invoke.return_value = response

    with pytest.raises(
        RuntimeError,
        match=f"Expected GeneratedAnswer, got {type(response).__name__}",
    ):
        generator.generate(
            question="What is the recovery target?",
            context=context,
        )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"context_window": 0}, "Context window must be at least 1"),
        ({"context_window": -1}, "Context window must be at least 1"),
        ({"max_output_tokens": 0}, "Maximum output tokens must be at least 1"),
        ({"max_output_tokens": -1}, "Maximum output tokens must be at least 1"),
        (
            {"max_output_tokens": 1000},
            "Maximum output tokens must be smaller than the context window",
        ),
        (
            {"max_output_tokens": 1001},
            "Maximum output tokens must be smaller than the context window",
        ),
        ({"temperature": -0.1}, "Temperature cannot be negative"),
    ],
)
def test_generator_rejects_invalid_configuration(
    generator_config, token_counter, chat_ollama, overrides, message
):
    with pytest.raises(ValueError, match=message):
        AnswerGenerator(
            token_counter=token_counter,
            **(generator_config | overrides),
        )

    chat_ollama.assert_not_called()


def test_generator_propagates_llm_initialization_error(
    generator_config, token_counter, chat_ollama
):
    chat_ollama.side_effect = RuntimeError("LLM initialization failed")

    with pytest.raises(RuntimeError, match="LLM initialization failed"):
        AnswerGenerator(token_counter=token_counter, **generator_config)


def test_generator_propagates_structured_output_configuration_error(
    generator_config, token_counter, chat_ollama
):
    chat_ollama.return_value.with_structured_output.side_effect = ValueError(
        "Structured output configuration failed"
    )

    with pytest.raises(ValueError, match="Structured output configuration failed"):
        AnswerGenerator(token_counter=token_counter, **generator_config)


def test_generate_propagates_token_counter_error(generator, context, token_counter, structured_llm):
    token_counter.count_messages.side_effect = RuntimeError("Tokenization failed")

    with pytest.raises(RuntimeError, match="Tokenization failed"):
        generator.generate(
            question="What is the recovery target?",
            context=context,
        )

    structured_llm.invoke.assert_not_called()


def test_generate_propagates_llm_invocation_error(generator, context, structured_llm):
    structured_llm.invoke.side_effect = ConnectionError("Ollama unavailable")

    with pytest.raises(ConnectionError, match="Ollama unavailable"):
        generator.generate(
            question="What is the recovery target?",
            context=context,
        )


def test_generate_propagates_output_parsing_error(generator, context, structured_llm):
    structured_llm.invoke.side_effect = OutputParserException("Invalid structured output")

    with pytest.raises(
        OutputParserException,
        match="Invalid structured output",
    ):
        generator.generate(
            question="What is the recovery target?",
            context=context,
        )
