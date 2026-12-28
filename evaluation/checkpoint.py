import hashlib
import os
import tempfile
from pathlib import Path

from evaluation.models import (
    EvaluationCheckpoint,
    EvaluationRunIdentity,
    GenerationEvaluationResult,
    RetrievalEvaluationResult,
)


def calculate_dataset_sha256(file_path: Path) -> str:
    with file_path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_checkpoint[ResultT: (RetrievalEvaluationResult, GenerationEvaluationResult)](
    file_path: Path,
    checkpoint_type: type[EvaluationCheckpoint[ResultT]],
    expected_identity: EvaluationRunIdentity,
) -> EvaluationCheckpoint[ResultT]:
    with file_path.open("r", encoding="utf-8") as f:
        checkpoint = checkpoint_type.model_validate_json(f.read())

    if checkpoint.identity != expected_identity:
        raise ValueError(f"Checkpoint identity mismatch: {file_path}")

    return checkpoint


def save_checkpoint[ResultT: (RetrievalEvaluationResult, GenerationEvaluationResult)](
    file_path: Path,
    checkpoint: EvaluationCheckpoint[ResultT],
) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    payload = checkpoint.model_dump_json(indent=2)

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=file_path.parent,
            prefix=f".{file_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(payload)
            temp_file.flush()
            os.fsync(temp_file.fileno())

        os.replace(temp_path, file_path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def prepare_checkpoint[ResultT: (RetrievalEvaluationResult, GenerationEvaluationResult)](
    file_path: Path,
    checkpoint_type: type[EvaluationCheckpoint[ResultT]],
    identity: EvaluationRunIdentity,
    resume: bool = False,
) -> EvaluationCheckpoint[ResultT]:
    if resume:
        return load_checkpoint(
            file_path=file_path,
            checkpoint_type=checkpoint_type,
            expected_identity=identity,
        )

    if file_path.exists() or file_path.is_symlink():
        raise FileExistsError(
            f"Checkpoint already exists: {file_path}. "
            "Use --resume or choose a different checkpoint path."
        )

    checkpoint = checkpoint_type(
        identity=identity,
        results=[],
    )

    save_checkpoint(
        file_path=file_path,
        checkpoint=checkpoint,
    )

    return checkpoint
