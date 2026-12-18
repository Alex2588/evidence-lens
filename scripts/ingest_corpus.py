import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import TypedDict, cast

from evidence_lens.bootstrap import bootstrap
from evidence_lens.ingestion.preparation.cache import calculate_document_hash

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_MANIFEST = _PROJECT_ROOT / "evaluation" / "corpus.json"


class CorpusDocument(TypedDict):
    title: str
    filename: str
    url: str
    sha256: str


class CorpusManifest(TypedDict):
    name: str
    version: int
    directory: str
    documents: list[CorpusDocument]


def load_manifest(file_path: Path) -> CorpusManifest:
    return cast(
        CorpusManifest,
        json.loads(file_path.read_text(encoding="utf-8")),
    )


def validate_corpus(manifest: CorpusManifest) -> list[Path]:
    directory = _PROJECT_ROOT / manifest["directory"]
    file_paths: list[Path] = []

    for document in manifest["documents"]:
        file_path = directory / document["filename"]

        if not file_path.is_file():
            raise FileNotFoundError(f"Corpus document not found: {file_path}")

        actual_hash = calculate_document_hash(file_path)

        if actual_hash != document["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {document['filename']}: "
                f"expected {document['sha256']}, got {actual_hash}"
            )

        file_paths.append(file_path)

    return file_paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and ingest a document corpus.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=_DEFAULT_MANIFEST,
    )
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    file_paths = validate_corpus(manifest)

    if not file_paths:
        raise ValueError("Corpus cannot be empty")

    print(f"Corpus: {manifest['name']} (v{manifest['version']})")
    print(f"Documents: {len(file_paths)}")
    print("Corpus validation passed")

    total_chunks = 0
    started_at = perf_counter()

    with bootstrap() as services:
        for index, file_path in enumerate(file_paths, start=1):
            print(f"\n[{index}/{len(file_paths)}] {file_path.name}")

            document_started_at = perf_counter()
            result = services.ingestion.ingest(file_path)
            duration = perf_counter() - document_started_at

            total_chunks += result.chunk_count

            print(result.model_dump_json(indent=2))
            print(f"Duration: {duration:.2f}s")

    total_duration = perf_counter() - started_at

    print("\n--- Ingestion summary ---")
    print(f"Documents: {len(file_paths)}")
    print(f"Total chunks: {total_chunks}")
    print(f"Total duration: {total_duration:.2f}s")


if __name__ == "__main__":
    main()
