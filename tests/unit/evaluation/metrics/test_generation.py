import asyncio
from types import SimpleNamespace
from unittest.mock import create_autospec, patch

import pytest
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import InstructorBaseRagasLLM

from evaluation.metrics.generation import (
    calculate_abstention_accuracy,
    calculate_answer_correctness,
    calculate_answer_relevancy,
    calculate_faithfulness,
)

_MODULE = "evaluation.metrics.generation"

_QUESTION = "What is the recovery target for Document Index?"
_ANSWER = "The recovery target is 60 minutes."
_REFERENCE_ANSWER = "Document Index has a recovery target of 60 minutes."
_CONTEXTS = [
    "Document Index has a recovery target of 60 minutes.",
    "Document Index is owned by Search.",
]


@pytest.fixture
def evaluator_llm():
    return create_autospec(
        InstructorBaseRagasLLM,
        instance=True,
        spec_set=True,
    )


@pytest.fixture
def evaluator_embeddings():
    return create_autospec(
        OpenAIEmbeddings,
        instance=True,
        spec_set=True,
    )


@pytest.fixture(
    params=["faithfulness", "correctness", "relevancy"],
)
def metric(request, evaluator_llm, evaluator_embeddings):
    arguments = {
        "question": _QUESTION,
        "answer": _ANSWER,
        "evaluator_llm": evaluator_llm,
    }

    constructor_arguments = {
        "llm": evaluator_llm,
    }

    scorer_arguments = {
        "user_input": _QUESTION,
        "response": _ANSWER,
    }

    match request.param:
        case "faithfulness":
            calculate = calculate_faithfulness
            scorer_name = "Faithfulness"
            minimum = 0.0

            arguments["retrieved_contexts"] = _CONTEXTS
            scorer_arguments["retrieved_contexts"] = _CONTEXTS

        case "correctness":
            calculate = calculate_answer_correctness
            scorer_name = "AnswerCorrectness"
            minimum = -0.25

            arguments["reference_answer"] = _REFERENCE_ANSWER
            arguments["evaluator_embeddings"] = evaluator_embeddings

            constructor_arguments["embeddings"] = evaluator_embeddings
            constructor_arguments["weights"] = [0.75, 0.25]

            scorer_arguments["reference"] = _REFERENCE_ANSWER

        case "relevancy":
            calculate = calculate_answer_relevancy
            scorer_name = "AnswerRelevancy"
            minimum = -1.0

            arguments["evaluator_embeddings"] = evaluator_embeddings

            constructor_arguments["embeddings"] = evaluator_embeddings
            constructor_arguments["strictness"] = 3

        case _:
            pytest.fail("Unknown metric")

    with patch(f"{_MODULE}.{scorer_name}", autospec=True) as scorer_class:
        yield SimpleNamespace(
            calculate=calculate,
            scorer_class=scorer_class,
            arguments=arguments,
            constructor_arguments=constructor_arguments,
            scorer_arguments=scorer_arguments,
            minimum=minimum,
        )


# Shared generation metric tests


@pytest.mark.parametrize("score", [0.0, 0.5, 1.0])
def test_metric_returns_score(metric, score):
    metric.scorer_class.return_value.ascore.return_value = SimpleNamespace(
        value=score,
    )

    result = asyncio.run(metric.calculate(**metric.arguments))

    assert isinstance(result, float)
    assert result == pytest.approx(score)


def test_metric_initializes_scorer_with_dependencies(metric):
    metric.scorer_class.return_value.ascore.return_value = SimpleNamespace(
        value=0.5,
    )

    asyncio.run(metric.calculate(**metric.arguments))

    metric.scorer_class.assert_called_once_with(
        **metric.constructor_arguments,
    )


def test_metric_forwards_evaluation_inputs(metric):
    metric.scorer_class.return_value.ascore.return_value = SimpleNamespace(
        value=0.5,
    )

    asyncio.run(metric.calculate(**metric.arguments))

    metric.scorer_class.return_value.ascore.assert_awaited_once_with(
        **metric.scorer_arguments,
    )


def test_metric_accepts_minimum_score(metric):
    metric.scorer_class.return_value.ascore.return_value = SimpleNamespace(
        value=metric.minimum,
    )

    result = asyncio.run(metric.calculate(**metric.arguments))

    assert result == pytest.approx(metric.minimum)


def test_metric_rejects_score_below_minimum(metric):
    metric.scorer_class.return_value.ascore.return_value = SimpleNamespace(
        value=metric.minimum - 0.01,
    )

    with pytest.raises(ValueError, match="Invalid .* score"):
        asyncio.run(metric.calculate(**metric.arguments))


@pytest.mark.parametrize(
    "score",
    [
        1.01,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
    ids=[
        "above-maximum",
        "nan",
        "positive-infinity",
        "negative-infinity",
    ],
)
def test_metric_rejects_invalid_score(metric, score):
    metric.scorer_class.return_value.ascore.return_value = SimpleNamespace(
        value=score,
    )

    with pytest.raises(ValueError, match="Invalid .* score"):
        asyncio.run(metric.calculate(**metric.arguments))


@pytest.mark.parametrize("question", ["", "   ", "\n"])
def test_metric_rejects_blank_question(metric, question):
    arguments = {
        **metric.arguments,
        "question": question,
    }

    with pytest.raises(ValueError, match="The question is empty"):
        asyncio.run(metric.calculate(**arguments))

    metric.scorer_class.assert_not_called()


@pytest.mark.parametrize("answer", ["", "   ", "\n"])
def test_metric_rejects_blank_answer(metric, answer):
    arguments = {
        **metric.arguments,
        "answer": answer,
    }

    with pytest.raises(ValueError, match="The answer is empty"):
        asyncio.run(metric.calculate(**arguments))

    metric.scorer_class.assert_not_called()


def test_metric_propagates_evaluation_error(metric):
    metric.scorer_class.return_value.ascore.side_effect = RuntimeError("Evaluator unavailable")

    with pytest.raises(RuntimeError, match="Evaluator unavailable"):
        asyncio.run(metric.calculate(**metric.arguments))


# Faithfulness


def test_faithfulness_returns_zero_for_empty_context(evaluator_llm):
    with patch(f"{_MODULE}.Faithfulness", autospec=True) as scorer_class:
        result = asyncio.run(
            calculate_faithfulness(
                question=_QUESTION,
                answer=_ANSWER,
                retrieved_contexts=[],
                evaluator_llm=evaluator_llm,
            )
        )

    assert result == 0.0
    scorer_class.assert_not_called()


# Answer Correctness


@pytest.mark.parametrize("reference_answer", ["", "   ", "\n"])
def test_answer_correctness_rejects_blank_reference_answer(
    evaluator_llm,
    evaluator_embeddings,
    reference_answer,
):
    with (
        patch(f"{_MODULE}.AnswerCorrectness", autospec=True) as scorer_class,
        pytest.raises(ValueError, match="The reference answer is empty"),
    ):
        asyncio.run(
            calculate_answer_correctness(
                question=_QUESTION,
                answer=_ANSWER,
                reference_answer=reference_answer,
                evaluator_llm=evaluator_llm,
                evaluator_embeddings=evaluator_embeddings,
            )
        )

    scorer_class.assert_not_called()


# Abstention Accuracy


@pytest.mark.parametrize(
    ("reference_answer", "abstained", "expected"),
    [
        (_REFERENCE_ANSWER, False, 1.0),
        (_REFERENCE_ANSWER, True, 0.0),
        (None, False, 0.0),
        (None, True, 1.0),
    ],
    ids=[
        "correct-answer-decision",
        "incorrect-abstention",
        "incorrect-answer-decision",
        "correct-abstention",
    ],
)
def test_calculate_abstention_accuracy(
    reference_answer,
    abstained,
    expected,
):
    result = calculate_abstention_accuracy(
        reference_answer=reference_answer,
        abstained=abstained,
    )

    assert result == expected
