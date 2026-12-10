from uuid import UUID

from qdrant_client import models


def build_document_filter(
    document_ids: list[UUID] | None,
) -> models.Filter | None:
    """Build a Qdrant filter restricting retrieval to specified documents.

    None represents unrestricted retrieval. An empty list represents
    an empty document scope, which callers should short-circuit.
    """
    if document_ids is None:
        return None

    return models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchAny(any=[str(document_id) for document_id in document_ids]),
            )
        ]
    )
