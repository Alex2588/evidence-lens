import argparse
from pathlib import Path
from time import perf_counter

from evidence_lens.bootstrap import bootstrap
from evidence_lens.models import RetrievalOptions

_QUESTIONS = [
    "What is the recovery target for Document Index?",
    "Who owns Document Index?",
    "What happens when the recovery target is exceeded?",
    "Who owns Document Index and what is its recovery target?",
    "When must a post-incident review be completed?",
    "What is the database backup frequency?",
    "What is the capital of France?",
    "What is the recovery target for Document Index and who must be notified if it is exceeded?",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("file_path", type=Path)
    args = parser.parse_args()

    with bootstrap() as services:
        started_at = perf_counter()
        document = services.ingestion.ingest(args.file_path)

        print("\n--- Ingestion ---")
        print(document.model_dump_json(indent=2))
        print(f"Duration: {perf_counter() - started_at:.2f}s")

        options = RetrievalOptions(
            limit=5,
            document_ids=[document.document_id],
        )

        for question in _QUESTIONS:
            started_at = perf_counter()

            result = services.rag.answer(
                question=question,
                options=options,
            )

            print(f"\nQuestion: {question}")
            print(f"Duration: {perf_counter() - started_at:.2f}s")
            print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
