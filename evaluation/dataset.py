from pathlib import Path

from pydantic import ValidationError

from evaluation.models import EvaluationSample


def load_dataset(file_path: Path) -> list[EvaluationSample]:
    samples: list[EvaluationSample] = []
    sample_ids: set[str] = set()

    with file_path.open(mode="r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                sample = EvaluationSample.model_validate_json(line)
            except ValidationError as e:
                raise ValueError(
                    f"Invalid evaluation sample in {file_path.name} at line {line_number}"
                ) from e

            if sample.id in sample_ids:
                raise ValueError(
                    f"Duplicate sample ID '{sample.id}' in {file_path.name} at line {line_number}"
                )

            sample_ids.add(sample.id)
            samples.append(sample)

    if not samples:
        raise ValueError(f"Evaluation dataset is empty: {file_path.name}")

    return samples
