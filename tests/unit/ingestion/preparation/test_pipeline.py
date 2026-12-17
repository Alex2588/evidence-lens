from unittest.mock import create_autospec
from uuid import NAMESPACE_URL, uuid5

import pytest

from evidence_lens.ingestion.preparation.cache import (
    DocumentCache,
    calculate_document_hash,
    generate_cache_key,
)
from evidence_lens.ingestion.preparation.chunker import DocumentChunker
from evidence_lens.ingestion.preparation.parser import DocumentParser
from evidence_lens.ingestion.preparation.pipeline import DocumentPreparationPipeline
from evidence_lens.models import DocumentChunk

_TOKENIZER_NAME = "test-tokenizer"
_MAX_TOKENS = 512


@pytest.fixture
def pipeline():
    parser = create_autospec(DocumentParser, instance=True, spec_set=True)
    chunker = create_autospec(DocumentChunker, instance=True, spec_set=True)
    cache = create_autospec(DocumentCache, instance=True, spec_set=True)

    chunker.tokenizer_name = _TOKENIZER_NAME
    chunker.max_tokens = _MAX_TOKENS

    service = DocumentPreparationPipeline(
        parser=parser,
        chunker=chunker,
        cache=cache,
    )

    return service, parser, chunker, cache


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


def test_prepare_on_cache_miss(pipeline, document_file, chunks):
    service, parser, chunker, cache = pipeline

    cache.get.return_value = None
    chunker.chunk.return_value = chunks

    result = service.prepare(document_file)

    assert result.chunks == chunks

    parser.parse.assert_called_once_with(file_path=document_file)
    chunker.chunk.assert_called_once_with(
        document=parser.parse.return_value,
        source=document_file.name,
    )

    key = cache.get.call_args.kwargs["key"]
    cache.put.assert_called_once_with(key=key, chunks=chunks)


def test_prepare_on_cache_hit(pipeline, document_file, chunks):
    service, parser, chunker, cache = pipeline

    cache.get.return_value = chunks

    result = service.prepare(document_file)

    assert result.chunks == chunks

    parser.parse.assert_not_called()
    chunker.chunk.assert_not_called()
    cache.put.assert_not_called()


@pytest.mark.parametrize(
    ("tokenizer_name", "max_tokens"),
    [
        ("tokenizer-a", 256),
        ("tokenizer-b", 1024),
    ],
)
def test_prepare_generates_cache_key_from_chunker_configuration(
    pipeline,
    document_file,
    chunks,
    tokenizer_name,
    max_tokens,
):
    service, _, chunker, cache = pipeline

    chunker.tokenizer_name = tokenizer_name
    chunker.max_tokens = max_tokens
    cache.get.return_value = None
    chunker.chunk.return_value = chunks

    service.prepare(document_file)

    expected_key = generate_cache_key(
        document_hash=calculate_document_hash(document_file),
        tokenizer=tokenizer_name,
        max_tokens=max_tokens,
    )

    cache.get.assert_called_once_with(key=expected_key)
    cache.put.assert_called_once_with(key=expected_key, chunks=chunks)


def test_prepare_updates_cached_source(pipeline, document_file, chunks):
    service, _, _, cache = pipeline

    original = chunks[0].model_copy(update={"source": "original.pdf"})
    cache.get.return_value = [original]

    result = service.prepare(document_file)

    assert result.chunks[0].source == document_file.name
    assert original.source == "original.pdf"


def test_prepare_handles_cached_empty_list(pipeline, document_file):
    service, parser, chunker, cache = pipeline

    cache.get.return_value = []

    assert service.prepare(document_file).chunks == []

    parser.parse.assert_not_called()
    chunker.chunk.assert_not_called()
    cache.put.assert_not_called()


def test_prepare_rejects_missing_file(pipeline, tmp_path):
    service, parser, chunker, cache = pipeline

    with pytest.raises(FileNotFoundError, match="Document not found"):
        service.prepare(tmp_path / "missing.pdf")

    cache.get.assert_not_called()
    parser.parse.assert_not_called()
    chunker.chunk.assert_not_called()


def test_prepare_rejects_directory(pipeline, tmp_path):
    service, _, _, cache = pipeline

    with pytest.raises(ValueError, match="Not a regular file"):
        service.prepare(tmp_path)

    cache.get.assert_not_called()


def test_prepare_rejects_empty_file(pipeline, tmp_path):
    service, _, _, cache = pipeline

    file_path = tmp_path / "empty.pdf"
    file_path.touch()

    with pytest.raises(ValueError, match="Document is empty"):
        service.prepare(file_path)

    cache.get.assert_not_called()


def test_prepare_propagates_parser_error(pipeline, document_file):
    service, parser, chunker, cache = pipeline

    cache.get.return_value = None
    parser.parse.side_effect = RuntimeError("Parsing failed")

    with pytest.raises(RuntimeError, match="Parsing failed"):
        service.prepare(document_file)

    chunker.chunk.assert_not_called()
    cache.put.assert_not_called()


def test_prepare_propagates_chunker_error(pipeline, document_file):
    service, _, chunker, cache = pipeline

    cache.get.return_value = None
    chunker.chunk.side_effect = RuntimeError("Chunking failed")

    with pytest.raises(RuntimeError, match="Chunking failed"):
        service.prepare(document_file)

    cache.put.assert_not_called()


def test_prepare_preserves_document_metadata(pipeline, document_file, chunks):
    service, _, _, cache = pipeline
    cache.get.return_value = chunks

    result = service.prepare(document_file)

    assert result.source == document_file.name
    assert result.content_hash == calculate_document_hash(document_file)
    assert result.document_id == uuid5(NAMESPACE_URL, result.content_hash)


def test_identical_documents_share_identity(pipeline, document_file, chunks, tmp_path):
    service, _, _, cache = pipeline
    cache.get.return_value = chunks

    copied_file = tmp_path / "copy.pdf"
    copied_file.write_bytes(document_file.read_bytes())

    original = service.prepare(document_file)
    copied = service.prepare(copied_file)

    assert original.document_id == copied.document_id
    assert original.content_hash == copied.content_hash
    assert original.source != copied.source


def test_modified_document_has_different_identity(pipeline, document_file, chunks):
    service, _, _, cache = pipeline
    cache.get.return_value = chunks

    original = service.prepare(document_file)

    document_file.write_bytes(b"Updated document")
    modified = service.prepare(document_file)

    assert original.document_id != modified.document_id
    assert original.content_hash != modified.content_hash
