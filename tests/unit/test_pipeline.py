from unittest.mock import patch

import pytest

from evidence_lens.ingestion.pipeline import IngestionPipeline
from evidence_lens.models import DocumentChunk


@pytest.fixture
def pipeline():
    with (
        patch("evidence_lens.ingestion.pipeline.DocumentParser") as parser_class,
        patch("evidence_lens.ingestion.pipeline.DocumentChunker") as chunker_class,
        patch("evidence_lens.ingestion.pipeline.DocumentCache") as cache_class,
    ):
        yield (
            IngestionPipeline(),
            parser_class.return_value,
            chunker_class.return_value,
            cache_class.return_value,
        )


@pytest.fixture
def document_file(tmp_path):
    file_path = tmp_path / "sample.pdf"
    file_path.write_bytes(b"Sample document")
    return file_path


@pytest.fixture
def chunks():
    return [
        DocumentChunk(
            text="Sample text",
            contextualized_text="Purpose\nSample text",
            source="sample.pdf",
            page_numbers=[1],
            headings=["Purpose"],
            chunk_index=0,
        )
    ]


def test_process_on_cache_miss(pipeline, document_file, chunks):
    service, parser, chunker, cache = pipeline

    cache.get.return_value = None
    chunker.chunk.return_value = chunks

    result = service.process(document_file)

    assert result == chunks

    parser.parse.assert_called_once_with(file_path=document_file)
    chunker.chunk.assert_called_once_with(
        document=parser.parse.return_value,
        source=document_file.name,
    )

    key = cache.get.call_args.kwargs["key"]
    cache.put.assert_called_once_with(key=key, chunks=chunks)


def test_process_on_cache_hit(pipeline, document_file, chunks):
    service, parser, chunker, cache = pipeline

    cache.get.return_value = chunks

    result = service.process(document_file)

    assert result == chunks

    parser.parse.assert_not_called()
    chunker.chunk.assert_not_called()
    cache.put.assert_not_called()


def test_process_updates_cached_source(pipeline, document_file, chunks):
    service, _, _, cache = pipeline

    original = chunks[0].model_copy(update={"source": "original.pdf"})
    cache.get.return_value = [original]

    result = service.process(document_file)

    assert result[0].source == document_file.name
    assert original.source == "original.pdf"


def test_process_handles_cached_empty_list(pipeline, document_file):
    service, parser, chunker, cache = pipeline

    cache.get.return_value = []

    assert service.process(document_file) == []

    parser.parse.assert_not_called()
    chunker.chunk.assert_not_called()
    cache.put.assert_not_called()


def test_process_rejects_missing_file(pipeline, tmp_path):
    service, parser, chunker, cache = pipeline

    with pytest.raises(FileNotFoundError, match="Document not found"):
        service.process(tmp_path / "missing.pdf")

    cache.get.assert_not_called()
    parser.parse.assert_not_called()
    chunker.chunk.assert_not_called()


def test_process_rejects_directory(pipeline, tmp_path):
    service, _, _, cache = pipeline

    with pytest.raises(ValueError, match="Not a regular file"):
        service.process(tmp_path)

    cache.get.assert_not_called()


def test_process_rejects_empty_file(pipeline, tmp_path):
    service, _, _, cache = pipeline

    file_path = tmp_path / "empty.pdf"
    file_path.touch()

    with pytest.raises(ValueError, match="Document is empty"):
        service.process(file_path)

    cache.get.assert_not_called()


def test_process_propagates_parser_error(pipeline, document_file):
    service, parser, chunker, cache = pipeline

    cache.get.return_value = None
    parser.parse.side_effect = RuntimeError("Parsing failed")

    with pytest.raises(RuntimeError, match="Parsing failed"):
        service.process(document_file)

    chunker.chunk.assert_not_called()
    cache.put.assert_not_called()


def test_process_propagates_chunker_error(pipeline, document_file):
    service, _, chunker, cache = pipeline

    cache.get.return_value = None
    chunker.chunk.side_effect = RuntimeError("Chunking failed")

    with pytest.raises(RuntimeError, match="Chunking failed"):
        service.process(document_file)

    cache.put.assert_not_called()


def test_close_releases_cache(pipeline):
    service, _, _, cache = pipeline

    service.close()

    cache.close.assert_called_once()
