from unittest.mock import patch

import pytest

from evidence_lens.ingestion.preparation.cache import DocumentCache
from evidence_lens.ingestion.preparation.chunker import DocumentChunker
from evidence_lens.ingestion.preparation.parser import DocumentParser
from evidence_lens.ingestion.preparation.pipeline import DocumentPreparationPipeline

pytestmark = pytest.mark.integration

_TOKENIZER_NAME = "Qwen/Qwen3-Embedding-4B"
_MAX_TOKENS = 512


@pytest.fixture(scope="module")
def parser():
    return DocumentParser()


@pytest.fixture(scope="module")
def chunker():
    return DocumentChunker(
        tokenizer_name=_TOKENIZER_NAME,
        max_tokens=_MAX_TOKENS,
    )


@pytest.fixture
def cache(tmp_path):
    instance = DocumentCache(
        cache_dir=tmp_path / "cache",
        expire_days=7,
    )

    try:
        yield instance
    finally:
        instance.close()


@pytest.fixture
def pipeline(parser, chunker, cache):
    return DocumentPreparationPipeline(
        parser=parser,
        chunker=chunker,
        cache=cache,
    )


def test_prepare_document(pipeline, sample_pdf):
    document = pipeline.prepare(sample_pdf)

    assert document.source == sample_pdf.name
    assert document.chunks
    assert all(chunk.source == document.source for chunk in document.chunks)
    assert any(
        "Document Index, Recovery target = 60 minutes" in chunk.text for chunk in document.chunks
    )


def test_prepare_reuses_cached_chunks(pipeline, sample_pdf, parser, chunker):
    original = pipeline.prepare(sample_pdf)

    with (
        patch.object(parser, "parse") as parse,
        patch.object(chunker, "chunk") as chunk,
    ):
        cached = pipeline.prepare(sample_pdf)

        assert cached == original
        parse.assert_not_called()
        chunk.assert_not_called()


def test_prepare_handles_identical_documents(pipeline, sample_pdf, tmp_path, parser, chunker):
    copied_file = tmp_path / "renamed.pdf"
    copied_file.write_bytes(sample_pdf.read_bytes())

    original = pipeline.prepare(sample_pdf)

    with (
        patch.object(parser, "parse") as parse,
        patch.object(chunker, "chunk") as chunk,
    ):
        copied = pipeline.prepare(copied_file)

        parse.assert_not_called()
        chunk.assert_not_called()

    assert copied.document_id == original.document_id
    assert copied.content_hash == original.content_hash
    assert copied.source == copied_file.name

    assert copied.chunks == [
        chunk.model_copy(update={"source": copied_file.name}) for chunk in original.chunks
    ]
