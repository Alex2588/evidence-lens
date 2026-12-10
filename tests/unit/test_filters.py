from uuid import UUID

import pytest
from qdrant_client import models

from evidence_lens.retrieval.filters import build_document_filter


def test_build_document_filter_returns_none_for_unrestricted_scope():
    assert build_document_filter(None) is None


@pytest.mark.parametrize(
    "document_ids",
    [
        [],
        [UUID("12345678-1234-5678-1234-567812345678")],
        [
            UUID("12345678-1234-5678-1234-567812345678"),
            UUID("87654321-4321-8765-4321-876543218765"),
        ],
    ],
    ids=["empty", "single-document", "multiple-documents"],
)
def test_build_document_filter_restricts_document_scope(document_ids):
    result = build_document_filter(document_ids)

    assert result == models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchAny(
                    any=[str(document_id) for document_id in document_ids],
                ),
            )
        ]
    )
