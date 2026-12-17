from pathlib import Path

import pytest

from evidence_lens.ingestion.preparation.chunker import DocumentChunker
from evidence_lens.ingestion.preparation.parser import DocumentParser
from evidence_lens.models import DocumentChunk

pytestmark = pytest.mark.integration

_TOKENIZER_NAME = "Qwen/Qwen3-Embedding-4B"
_MAX_TOKENS = 512


@pytest.fixture(scope="module")
def chunks(sample_pdf: Path) -> list[DocumentChunk]:
    document = DocumentParser().parse(sample_pdf)

    chunker = DocumentChunker(
        tokenizer_name=_TOKENIZER_NAME,
        max_tokens=_MAX_TOKENS,
    )

    return chunker.chunk(document, source=sample_pdf.name)


def test_chunk_produces_document_chunks(chunks):
    assert chunks
    assert all(isinstance(chunk, DocumentChunk) for chunk in chunks)


def test_chunk_preserves_source(chunks):
    assert all(chunk.source == "sample.pdf" for chunk in chunks)


def test_chunk_preserves_page_provenance(chunks):
    pages = {page for chunk in chunks for page in chunk.page_numbers}

    assert pages == {1, 2}


def test_chunk_contextualizes_headings(chunks):
    chunk = next(chunk for chunk in chunks if "1. Purpose" in chunk.headings)

    assert "1. Purpose" in chunk.contextualized_text
    assert chunk.text in chunk.contextualized_text


def test_chunk_preserves_table_content(chunks):
    assert any("Document Index, Recovery target = 60 minutes" in chunk.text for chunk in chunks)
