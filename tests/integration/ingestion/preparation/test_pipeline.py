from unittest.mock import patch

import pytest

from evidence_lens.config import Settings
from evidence_lens.ingestion.preparation.pipeline import DocumentPreparationPipeline

pytestmark = pytest.mark.integration


@pytest.fixture
def pipeline(tmp_path):
    settings = Settings(cache_dir=tmp_path / "cache")

    with patch(
        "evidence_lens.ingestion.preparation.cache.get_settings",
        return_value=settings,
    ):
        instance = DocumentPreparationPipeline()

        try:
            yield instance
        finally:
            instance.close()


def test_prepare_document(pipeline, sample_pdf):
    document = pipeline.prepare(sample_pdf)

    assert document.source == sample_pdf.name
    assert document.chunks
    assert all(chunk.source == document.source for chunk in document.chunks)
    assert any(
        "Document Index, Recovery target = 60 minutes" in chunk.text for chunk in document.chunks
    )


def test_prepare_reuses_cached_chunks(pipeline, sample_pdf):
    original = pipeline.prepare(sample_pdf)

    with patch.object(pipeline._parser, "parse") as parser:
        cached = pipeline.prepare(sample_pdf)

        assert cached == original
        parser.assert_not_called()


def test_prepare_handles_identical_documents(pipeline, sample_pdf, tmp_path):
    copied_file = tmp_path / "renamed.pdf"
    copied_file.write_bytes(sample_pdf.read_bytes())

    original = pipeline.prepare(sample_pdf)

    with patch.object(pipeline._parser, "parse") as parser:
        copied = pipeline.prepare(copied_file)

        parser.assert_not_called()

    assert copied.document_id == original.document_id
    assert copied.content_hash == original.content_hash
    assert copied.source == copied_file.name

    assert copied.chunks == [
        chunk.model_copy(update={"source": copied_file.name}) for chunk in original.chunks
    ]
