import argparse
from time import perf_counter

from evidence_lens.bootstrap import bootstrap
from evidence_lens.models import RetrievalOptions


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Query the indexed document corpus.",
    )
    parser.add_argument("question", type=str)
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    options = RetrievalOptions(limit=args.limit)

    with bootstrap() as services:
        started_at = perf_counter()

        result = services.rag.answer(
            question=args.question,
            options=options,
        )

        duration = perf_counter() - started_at

        print(result.model_dump_json(indent=2))
        print(f"\nDuration: {duration:.2f}s")


if __name__ == "__main__":
    main()
