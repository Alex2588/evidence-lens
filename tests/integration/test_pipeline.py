from pathlib import Path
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
        yield instance
        instance.close()


@pytest.fixture
def document_file():
    return Path(__file__).resolve().parents[1] / "fixtures" / "sample.pdf"


def test_prepare_document(pipeline, document_file):
    document = pipeline.prepare(document_file)

    assert document.source == document_file.name
    assert document.chunks
    assert all(chunk.source == document.source for chunk in document.chunks)
    assert any(
        "Document Index, Recovery target = 60 minutes" in chunk.text for chunk in document.chunks
    )


def test_process_reuses_cached_chunks(pipeline, document_file):
    original = pipeline.prepare(document_file)

    with patch.object(pipeline._parser, "parse") as parser:
        cached = pipeline.prepare(document_file)

        assert cached == original
        parser.assert_not_called()


def test_process_handles_identical_documents(pipeline, document_file, tmp_path):
    copied_file = tmp_path / "renamed.pdf"
    copied_file.write_bytes(document_file.read_bytes())

    original = pipeline.prepare(document_file)

    with patch.object(pipeline._parser, "parse") as parser:
        copied = pipeline.prepare(copied_file)

        parser.assert_not_called()

    assert copied.document_id == original.document_id
    assert copied.content_hash == original.content_hash
    assert copied.source == copied_file.name

    assert copied.chunks == [
        chunk.model_copy(update={"source": copied_file.name}) for chunk in original.chunks
    ]
