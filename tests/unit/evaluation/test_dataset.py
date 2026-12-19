import json

import pytest
from pydantic import ValidationError

from evaluation.dataset import load_dataset
from evaluation.models import EvaluationSample, QuestionCategory


def make_sample(sample_id="q001"):
    return {
        "id": sample_id,
        "question": "What is RTO?",
        "reference_answer": "Recovery Time Objective.",
        "reference_evidence": [
            {
                "source": "reliability-pillar.pdf",
                "page_numbers": [237],
                "text": "Recovery Time Objective (RTO)",
            }
        ],
        "category": "factual",
    }


def write_dataset(file_path, samples):
    file_path.write_text(
        "\n".join(json.dumps(sample, ensure_ascii=False) for sample in samples),
        encoding="utf-8",
    )

    return file_path


def test_load_dataset_returns_validated_samples(tmp_path):
    sample = make_sample()
    file_path = write_dataset(tmp_path / "dataset.jsonl", [sample])

    result = load_dataset(file_path)

    assert result == [EvaluationSample.model_validate(sample)]


def test_load_dataset_preserves_sample_order(tmp_path):
    samples = [
        make_sample("q003"),
        make_sample("q001"),
        make_sample("q002"),
    ]
    file_path = write_dataset(tmp_path / "dataset.jsonl", samples)

    result = load_dataset(file_path)

    assert [sample.id for sample in result] == [
        "q003",
        "q001",
        "q002",
    ]


def test_load_dataset_skips_blank_lines(tmp_path):
    file_path = tmp_path / "dataset.jsonl"
    file_path.write_text(
        f"\n{json.dumps(make_sample('q001'))}\n  \n\t\n{json.dumps(make_sample('q002'))}\n\n",
        encoding="utf-8",
    )

    result = load_dataset(file_path)

    assert [sample.id for sample in result] == ["q001", "q002"]


def test_load_dataset_supports_utf8(tmp_path):
    sample = make_sample()
    sample["question"] = "Що таке RTO?"

    file_path = write_dataset(tmp_path / "dataset.jsonl", [sample])

    assert load_dataset(file_path)[0].question == "Що таке RTO?"


def test_load_dataset_rejects_duplicate_ids(tmp_path):
    file_path = write_dataset(
        tmp_path / "dataset.jsonl",
        [make_sample("q001"), make_sample("q001")],
    )

    with pytest.raises(
        ValueError,
        match="Duplicate sample ID 'q001' in dataset.jsonl at line 2",
    ):
        load_dataset(file_path)


@pytest.mark.parametrize("content", ["", "\n", " \n\t\n"])
def test_load_dataset_rejects_empty_dataset(tmp_path, content):
    file_path = tmp_path / "dataset.jsonl"
    file_path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="Evaluation dataset is empty"):
        load_dataset(file_path)


def test_load_dataset_propagates_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.jsonl")


def test_load_dataset_rejects_invalid_json(tmp_path):
    file_path = tmp_path / "dataset.jsonl"
    file_path.write_text(
        f"{json.dumps(make_sample())}\n\ninvalid json\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Invalid evaluation sample in dataset.jsonl at line 3",
    ) as exc_info:
        load_dataset(file_path)

    assert isinstance(exc_info.value.__cause__, ValidationError)


@pytest.mark.parametrize(
    "field",
    [
        "id",
        "question",
        "reference_answer",
        "reference_evidence",
        "category",
    ],
)
def test_load_dataset_rejects_missing_required_fields(tmp_path, field):
    sample = make_sample()
    del sample[field]

    file_path = write_dataset(tmp_path / "dataset.jsonl", [sample])

    with pytest.raises(ValueError, match="Invalid evaluation sample"):
        load_dataset(file_path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", ""),
        ("id", "   "),
        ("question", ""),
        ("question", "   "),
        ("reference_answer", ""),
        ("reference_answer", "   "),
        ("category", "unknown"),
        ("reference_evidence", []),
        ("reference_answer", None),
        ("category", "unanswerable"),
        ("unexpected_field", "value"),
    ],
)
def test_load_dataset_rejects_invalid_samples(tmp_path, field, value):
    sample = make_sample()
    sample[field] = value

    file_path = write_dataset(tmp_path / "dataset.jsonl", [sample])

    with pytest.raises(ValueError, match="Invalid evaluation sample"):
        load_dataset(file_path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source", ""),
        ("source", "   "),
        ("text", ""),
        ("text", "   "),
        ("page_numbers", []),
        ("page_numbers", [0]),
        ("page_numbers", [-1]),
        ("unexpected_field", "value"),
    ],
)
def test_load_dataset_rejects_invalid_reference_evidence(
    tmp_path,
    field,
    value,
):
    sample = make_sample()
    sample["reference_evidence"][0][field] = value

    file_path = write_dataset(tmp_path / "dataset.jsonl", [sample])

    with pytest.raises(ValueError, match="Invalid evaluation sample"):
        load_dataset(file_path)


@pytest.mark.parametrize("category", ["unanswerable", "adversarial"])
def test_load_dataset_accepts_samples_without_reference_answer(
    tmp_path,
    category,
):
    sample = make_sample()
    sample["reference_answer"] = None
    sample["reference_evidence"] = []
    sample["category"] = category

    file_path = write_dataset(tmp_path / "dataset.jsonl", [sample])

    result = load_dataset(file_path)

    assert result[0].reference_answer is None
    assert result[0].reference_evidence == []
    assert result[0].category == QuestionCategory(category)


@pytest.mark.parametrize(
    "category",
    [
        "factual",
        "semantic",
        "intra_document",
        "cross_document",
        "comparative",
    ],
)
def test_load_dataset_rejects_answerable_categories_without_answer(
    tmp_path,
    category,
):
    sample = make_sample()
    sample["reference_answer"] = None
    sample["reference_evidence"] = []
    sample["category"] = category

    file_path = write_dataset(tmp_path / "dataset.jsonl", [sample])

    with pytest.raises(ValueError, match="Invalid evaluation sample"):
        load_dataset(file_path)


def test_load_dataset_accepts_answerable_adversarial_sample(tmp_path):
    sample = make_sample()
    sample["category"] = "adversarial"

    file_path = write_dataset(tmp_path / "dataset.jsonl", [sample])

    result = load_dataset(file_path)

    assert result[0].category == QuestionCategory.ADVERSARIAL
    assert result[0].reference_answer is not None
    assert result[0].reference_evidence


def test_load_dataset_strips_whitespace(tmp_path):
    sample = make_sample()
    sample["id"] = " q001 "
    sample["question"] = " What is RTO? "
    sample["reference_answer"] = " Recovery Time Objective. "
    sample["reference_evidence"][0]["source"] = " reliability-pillar.pdf "
    sample["reference_evidence"][0]["text"] = " Recovery Time Objective (RTO) "

    file_path = write_dataset(tmp_path / "dataset.jsonl", [sample])

    assert load_dataset(file_path) == [EvaluationSample.model_validate(make_sample())]
