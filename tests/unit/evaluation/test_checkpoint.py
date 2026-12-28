import hashlib
import json
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from evaluation.checkpoint import (
    calculate_dataset_sha256,
    load_checkpoint,
    prepare_checkpoint,
    save_checkpoint,
)
from evaluation.models import (
    EvaluationCheckpoint,
    EvaluationRunIdentity,
    GenerationEvaluationResult,
    QuestionCategory,
    RetrievalEvaluationResult,
)

_MODULE = "evaluation.checkpoint"


@pytest.fixture
def retrieval_identity():
    return EvaluationRunIdentity(
        evaluation_type="retrieval",
        dataset_sha256="a" * 64,
        sample_ids=["q001", "q002"],
        configuration={
            "k": 5,
            "semantic_evaluation": True,
            "evaluator": {
                "model": "qwen3:30b-a3b",
                "temperature": 0.0,
            },
        },
    )


@pytest.fixture
def generation_identity():
    return EvaluationRunIdentity(
        evaluation_type="generation",
        dataset_sha256="a" * 64,
        sample_ids=["q001", "q002"],
        configuration={
            "k": 5,
            "generator": {
                "model": "qwen3:30b-a3b",
            },
            "evaluator": {
                "model": "gpt-oss:20b",
                "temperature": 0.0,
            },
        },
    )


@pytest.fixture
def retrieval_result():
    return RetrievalEvaluationResult(
        sample_id="q001",
        category=QuestionCategory.FACTUAL,
        page_precision=0.5,
        page_recall=1.0,
        reciprocal_rank=1.0,
        retrieval_duration_seconds=0.1,
        context_precision=0.8,
        context_recall=1.0,
    )


@pytest.fixture
def generation_result():
    return GenerationEvaluationResult(
        sample_id="q001",
        category=QuestionCategory.FACTUAL,
        answer="The recovery target is 60 minutes.",
        answerable=True,
        abstained=False,
        faithfulness=1.0,
        answer_correctness=0.9,
        answer_relevancy=0.8,
        abstention_accuracy=1.0,
        rag_duration_seconds=2.5,
    )


@pytest.fixture
def retrieval_checkpoint(retrieval_identity, retrieval_result):
    return EvaluationCheckpoint[RetrievalEvaluationResult](
        identity=retrieval_identity,
        results=[retrieval_result],
    )


@pytest.fixture
def generation_checkpoint(generation_identity, generation_result):
    return EvaluationCheckpoint[GenerationEvaluationResult](
        identity=generation_identity,
        results=[generation_result],
    )


# Dataset fingerprint


def test_calculate_dataset_sha256(tmp_path):
    file_path = tmp_path / "dataset.jsonl"
    content = b'{"id": "q001"}\n'

    file_path.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()

    assert calculate_dataset_sha256(file_path) == expected


def test_calculate_dataset_sha256_is_independent_of_filename(tmp_path):
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"

    first.write_bytes(b"Sample dataset")
    second.write_bytes(b"Sample dataset")

    assert calculate_dataset_sha256(first) == calculate_dataset_sha256(second)


def test_calculate_dataset_sha256_detects_content_changes(tmp_path):
    file_path = tmp_path / "dataset.jsonl"

    file_path.write_bytes(b"Original dataset")
    original = calculate_dataset_sha256(file_path)

    file_path.write_bytes(b"Modified dataset")

    assert calculate_dataset_sha256(file_path) != original


def test_calculate_dataset_sha256_handles_empty_file(tmp_path):
    file_path = tmp_path / "dataset.jsonl"
    file_path.write_bytes(b"")

    assert calculate_dataset_sha256(file_path) == hashlib.sha256(b"").hexdigest()


def test_calculate_dataset_sha256_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        calculate_dataset_sha256(tmp_path / "missing.jsonl")


# Checkpoint round trips


def test_retrieval_checkpoint_round_trip(
    tmp_path,
    retrieval_checkpoint,
):
    file_path = tmp_path / "retrieval.json"

    save_checkpoint(file_path, retrieval_checkpoint)

    loaded = load_checkpoint(
        file_path=file_path,
        checkpoint_type=EvaluationCheckpoint[RetrievalEvaluationResult],
        expected_identity=retrieval_checkpoint.identity,
    )

    assert loaded == retrieval_checkpoint
    assert isinstance(loaded.results[0], RetrievalEvaluationResult)


def test_generation_checkpoint_round_trip(
    tmp_path,
    generation_checkpoint,
):
    file_path = tmp_path / "generation.json"

    save_checkpoint(file_path, generation_checkpoint)

    loaded = load_checkpoint(
        file_path=file_path,
        checkpoint_type=EvaluationCheckpoint[GenerationEvaluationResult],
        expected_identity=generation_checkpoint.identity,
    )

    assert loaded == generation_checkpoint
    assert isinstance(loaded.results[0], GenerationEvaluationResult)


def test_empty_checkpoint_round_trip(tmp_path, retrieval_identity):
    file_path = tmp_path / "checkpoint.json"

    checkpoint = EvaluationCheckpoint[RetrievalEvaluationResult](
        identity=retrieval_identity,
        results=[],
    )

    save_checkpoint(file_path, checkpoint)

    loaded = load_checkpoint(
        file_path=file_path,
        checkpoint_type=EvaluationCheckpoint[RetrievalEvaluationResult],
        expected_identity=retrieval_identity,
    )

    assert loaded == checkpoint
    assert loaded.results == []


def test_save_checkpoint_creates_parent_directories(
    tmp_path,
    retrieval_checkpoint,
):
    file_path = tmp_path / "evaluation" / "checkpoints" / "retrieval.json"

    save_checkpoint(file_path, retrieval_checkpoint)

    assert file_path.is_file()


# Loading and compatibility validation


def test_load_checkpoint_rejects_missing_file(
    tmp_path,
    retrieval_identity,
):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(
            file_path=tmp_path / "missing.json",
            checkpoint_type=EvaluationCheckpoint[RetrievalEvaluationResult],
            expected_identity=retrieval_identity,
        )


@pytest.mark.parametrize(
    "identity_update",
    [
        {"dataset_sha256": "b" * 64},
        {"sample_ids": ["q001"]},
        {"sample_ids": ["q002", "q001"]},
        {"configuration": {"k": 10}},
        {"evaluation_type": "generation"},
    ],
    ids=[
        "dataset-changed",
        "sample-selection-changed",
        "sample-order-changed",
        "configuration-changed",
        "evaluation-type-changed",
    ],
)
def test_load_checkpoint_rejects_identity_mismatch(
    tmp_path,
    retrieval_checkpoint,
    identity_update,
):
    file_path = tmp_path / "checkpoint.json"

    save_checkpoint(file_path, retrieval_checkpoint)

    expected_identity = retrieval_checkpoint.identity.model_copy(
        update=identity_update,
    )

    with pytest.raises(ValueError, match="Checkpoint identity mismatch"):
        load_checkpoint(
            file_path=file_path,
            checkpoint_type=EvaluationCheckpoint[RetrievalEvaluationResult],
            expected_identity=expected_identity,
        )


def test_load_checkpoint_rejects_changed_evaluator(
    tmp_path,
    retrieval_checkpoint,
):
    file_path = tmp_path / "checkpoint.json"

    save_checkpoint(file_path, retrieval_checkpoint)

    configuration = {
        **retrieval_checkpoint.identity.configuration,
        "evaluator": {
            "model": "gpt-oss:20b",
            "temperature": 0.0,
        },
    }

    expected_identity = retrieval_checkpoint.identity.model_copy(
        update={"configuration": configuration},
    )

    with pytest.raises(ValueError, match="Checkpoint identity mismatch"):
        load_checkpoint(
            file_path=file_path,
            checkpoint_type=EvaluationCheckpoint[RetrievalEvaluationResult],
            expected_identity=expected_identity,
        )


@pytest.mark.parametrize(
    "content",
    [
        "",
        "{",
        "not valid JSON",
        "[]",
        "null",
        "{}",
    ],
)
def test_load_checkpoint_rejects_invalid_content(
    tmp_path,
    retrieval_identity,
    content,
):
    file_path = tmp_path / "checkpoint.json"
    file_path.write_text(content, encoding="utf-8")

    with pytest.raises(ValidationError):
        load_checkpoint(
            file_path=file_path,
            checkpoint_type=EvaluationCheckpoint[RetrievalEvaluationResult],
            expected_identity=retrieval_identity,
        )


def test_load_checkpoint_rejects_incompatible_result_type(
    tmp_path,
    generation_checkpoint,
):
    file_path = tmp_path / "checkpoint.json"

    save_checkpoint(file_path, generation_checkpoint)

    with pytest.raises(ValidationError):
        load_checkpoint(
            file_path=file_path,
            checkpoint_type=EvaluationCheckpoint[RetrievalEvaluationResult],
            expected_identity=generation_checkpoint.identity,
        )


def test_load_checkpoint_rejects_inconsistent_evaluation_type(
    tmp_path,
    retrieval_checkpoint,
):
    file_path = tmp_path / "checkpoint.json"

    payload = retrieval_checkpoint.model_dump(mode="json")
    payload["identity"]["evaluation_type"] = "generation"

    file_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValidationError, match="Result type is inconsistent"):
        load_checkpoint(
            file_path=file_path,
            checkpoint_type=EvaluationCheckpoint[RetrievalEvaluationResult],
            expected_identity=retrieval_checkpoint.identity,
        )


def test_load_checkpoint_rejects_duplicate_results(
    tmp_path,
    retrieval_checkpoint,
):
    file_path = tmp_path / "checkpoint.json"

    payload = retrieval_checkpoint.model_dump(mode="json")
    payload["results"].append(payload["results"][0])

    file_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValidationError, match="Duplicate result"):
        load_checkpoint(
            file_path=file_path,
            checkpoint_type=EvaluationCheckpoint[RetrievalEvaluationResult],
            expected_identity=retrieval_checkpoint.identity,
        )


def test_load_checkpoint_rejects_unexpected_sample_id(
    tmp_path,
    retrieval_checkpoint,
):
    file_path = tmp_path / "checkpoint.json"

    payload = retrieval_checkpoint.model_dump(mode="json")
    payload["results"][0]["sample_id"] = "unknown-sample"

    file_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValidationError, match="is not in identity.sample_ids"):
        load_checkpoint(
            file_path=file_path,
            checkpoint_type=EvaluationCheckpoint[RetrievalEvaluationResult],
            expected_identity=retrieval_checkpoint.identity,
        )


def test_load_checkpoint_rejects_unsupported_schema_version(
    tmp_path,
    retrieval_checkpoint,
):
    file_path = tmp_path / "checkpoint.json"

    payload = retrieval_checkpoint.model_dump(mode="json")
    payload["schema_version"] = 2

    file_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValidationError, match="schema_version"):
        load_checkpoint(
            file_path=file_path,
            checkpoint_type=EvaluationCheckpoint[RetrievalEvaluationResult],
            expected_identity=retrieval_checkpoint.identity,
        )


# Atomic persistence


def test_save_checkpoint_replaces_existing_checkpoint(
    tmp_path,
    retrieval_checkpoint,
    retrieval_result,
):
    file_path = tmp_path / "checkpoint.json"

    save_checkpoint(file_path, retrieval_checkpoint)

    updated_checkpoint = EvaluationCheckpoint[RetrievalEvaluationResult](
        identity=retrieval_checkpoint.identity,
        results=[
            retrieval_result,
            retrieval_result.model_copy(update={"sample_id": "q002"}),
        ],
    )

    save_checkpoint(file_path, updated_checkpoint)

    loaded = load_checkpoint(
        file_path=file_path,
        checkpoint_type=EvaluationCheckpoint[RetrievalEvaluationResult],
        expected_identity=retrieval_checkpoint.identity,
    )

    assert loaded == updated_checkpoint
    assert len(loaded.results) == 2


def test_save_checkpoint_leaves_no_temporary_files(
    tmp_path,
    retrieval_checkpoint,
):
    file_path = tmp_path / "checkpoint.json"

    save_checkpoint(file_path, retrieval_checkpoint)

    assert list(tmp_path.iterdir()) == [file_path]


@pytest.mark.parametrize(
    "operation",
    ["fsync", "replace"],
)
def test_save_checkpoint_preserves_existing_file_on_failure(
    tmp_path,
    retrieval_checkpoint,
    retrieval_result,
    operation,
):
    file_path = tmp_path / "checkpoint.json"

    save_checkpoint(file_path, retrieval_checkpoint)
    original_content = file_path.read_bytes()

    updated_checkpoint = EvaluationCheckpoint[RetrievalEvaluationResult](
        identity=retrieval_checkpoint.identity,
        results=[
            retrieval_result,
            retrieval_result.model_copy(update={"sample_id": "q002"}),
        ],
    )

    with (
        patch(
            f"{_MODULE}.os.{operation}",
            side_effect=OSError("Persistence failed"),
        ),
        pytest.raises(OSError, match="Persistence failed"),
    ):
        save_checkpoint(file_path, updated_checkpoint)

    assert file_path.read_bytes() == original_content
    assert list(tmp_path.iterdir()) == [file_path]


@pytest.mark.parametrize(
    "operation",
    ["fsync", "replace"],
)
def test_save_checkpoint_cleans_up_failed_initial_write(
    tmp_path,
    retrieval_checkpoint,
    operation,
):
    file_path = tmp_path / "checkpoint.json"

    with (
        patch(
            f"{_MODULE}.os.{operation}",
            side_effect=OSError("Persistence failed"),
        ),
        pytest.raises(OSError, match="Persistence failed"),
    ):
        save_checkpoint(file_path, retrieval_checkpoint)

    assert not file_path.exists()
    assert list(tmp_path.iterdir()) == []


def test_save_checkpoint_cleans_up_on_keyboard_interrupt(
    tmp_path,
    retrieval_checkpoint,
    retrieval_result,
):
    file_path = tmp_path / "checkpoint.json"

    save_checkpoint(file_path, retrieval_checkpoint)
    original_content = file_path.read_bytes()

    updated_checkpoint = EvaluationCheckpoint[RetrievalEvaluationResult](
        identity=retrieval_checkpoint.identity,
        results=[
            retrieval_result,
            retrieval_result.model_copy(update={"sample_id": "q002"}),
        ],
    )

    with (
        patch(
            f"{_MODULE}.os.replace",
            side_effect=KeyboardInterrupt,
        ),
        pytest.raises(KeyboardInterrupt),
    ):
        save_checkpoint(file_path, updated_checkpoint)

    assert file_path.read_bytes() == original_content
    assert list(tmp_path.iterdir()) == [file_path]


def test_prepare_checkpoint_creates_empty_checkpoint(
    tmp_path,
    retrieval_identity,
):
    file_path = tmp_path / "checkpoint.json"

    checkpoint = prepare_checkpoint(
        file_path=file_path,
        checkpoint_type=EvaluationCheckpoint[RetrievalEvaluationResult],
        identity=retrieval_identity,
    )

    assert checkpoint.identity == retrieval_identity
    assert checkpoint.results == []
    assert file_path.is_file()

    loaded = load_checkpoint(
        file_path=file_path,
        checkpoint_type=EvaluationCheckpoint[RetrievalEvaluationResult],
        expected_identity=retrieval_identity,
    )

    assert loaded == checkpoint


def test_prepare_checkpoint_resumes_existing_checkpoint(
    tmp_path,
    retrieval_checkpoint,
):
    file_path = tmp_path / "checkpoint.json"

    save_checkpoint(file_path, retrieval_checkpoint)
    original_content = file_path.read_bytes()

    checkpoint = prepare_checkpoint(
        file_path=file_path,
        checkpoint_type=EvaluationCheckpoint[RetrievalEvaluationResult],
        identity=retrieval_checkpoint.identity,
        resume=True,
    )

    assert checkpoint == retrieval_checkpoint
    assert file_path.read_bytes() == original_content


def test_prepare_checkpoint_rejects_existing_checkpoint_without_resume(
    tmp_path,
    retrieval_checkpoint,
):
    file_path = tmp_path / "checkpoint.json"

    save_checkpoint(file_path, retrieval_checkpoint)
    original_content = file_path.read_bytes()

    with pytest.raises(FileExistsError, match="Checkpoint already exists"):
        prepare_checkpoint(
            file_path=file_path,
            checkpoint_type=EvaluationCheckpoint[RetrievalEvaluationResult],
            identity=retrieval_checkpoint.identity,
        )

    assert file_path.read_bytes() == original_content


def test_prepare_checkpoint_rejects_missing_checkpoint_on_resume(
    tmp_path,
    retrieval_identity,
):
    file_path = tmp_path / "checkpoint.json"

    with pytest.raises(FileNotFoundError):
        prepare_checkpoint(
            file_path=file_path,
            checkpoint_type=EvaluationCheckpoint[RetrievalEvaluationResult],
            identity=retrieval_identity,
            resume=True,
        )

    assert not file_path.exists()


def test_prepare_checkpoint_rejects_incompatible_checkpoint(
    tmp_path,
    retrieval_checkpoint,
):
    file_path = tmp_path / "checkpoint.json"

    save_checkpoint(file_path, retrieval_checkpoint)
    original_content = file_path.read_bytes()

    expected_identity = retrieval_checkpoint.identity.model_copy(
        update={"dataset_sha256": "b" * 64},
    )

    with pytest.raises(ValueError, match="Checkpoint identity mismatch"):
        prepare_checkpoint(
            file_path=file_path,
            checkpoint_type=EvaluationCheckpoint[RetrievalEvaluationResult],
            identity=expected_identity,
            resume=True,
        )

    assert file_path.read_bytes() == original_content
