from uuid import uuid4

import pytest

from evidence_lens.models import (
    ContextPassage,
    DocumentChunk,
    RetrievedContext,
    SearchResult,
)


@pytest.fixture
def retrieved_context() -> RetrievedContext:
    document_id = uuid4()

    texts = [
        ("Recovery targets", "The recovery target is 60 minutes."),
        ("Service ownership", "Document Index is owned by Search."),
        ("Escalation procedure", "Notify the platform team."),
    ]

    return RetrievedContext(
        passages=[
            ContextPassage(
                passage_id=f"P{i + 1}",
                search_result=SearchResult(
                    chunk_id=uuid4(),
                    document_id=document_id,
                    score=0.9 - i * 0.1,
                    chunk=DocumentChunk(
                        text=text,
                        contextualized_text=f"{heading}\n{text}",
                        source="sample.pdf",
                        page_numbers=[1],
                        headings=[heading],
                        chunk_index=i,
                    ),
                ),
            )
            for i, (heading, text) in enumerate(texts)
        ]
    )
