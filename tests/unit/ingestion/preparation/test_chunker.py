from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from docling_core.transforms.chunker.doc_chunk import DocChunk, DocMeta
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
)

from evidence_lens.ingestion.preparation.chunker import DocumentChunker
from evidence_lens.models import DocumentChunk

_MODULE = "evidence_lens.ingestion.preparation.chunker"
_TOKENIZER_NAME = "test-tokenizer"
_MAX_TOKENS = 512


@pytest.fixture
def chunker():
    with (
        patch(f"{_MODULE}.AutoTokenizer"),
        patch(f"{_MODULE}.HuggingFaceTokenizer"),
        patch(f"{_MODULE}.HybridChunker") as chunker_class,
    ):
        instance = DocumentChunker(
            tokenizer_name=_TOKENIZER_NAME,
            max_tokens=_MAX_TOKENS,
        )

        yield instance, chunker_class.return_value


def make_chunk(
    text="Sample text",
    headings=None,
    pages=(1,),
):
    document = DoclingDocument(name="sample")

    doc_items = [
        document.add_text(
            label=DocItemLabel.TEXT,
            text=text,
            prov=ProvenanceItem(
                page_no=page,
                bbox=BoundingBox(l=0, t=100, r=100, b=0),
                charspan=(0, len(text)),
            ),
        )
        for page in pages
    ]

    return DocChunk(
        text=text,
        meta=DocMeta(
            headings=headings,
            doc_items=doc_items,
        ),
    )


def test_chunker_initializes_with_supplied_configuration():
    with (
        patch(f"{_MODULE}.AutoTokenizer") as auto_tokenizer,
        patch(f"{_MODULE}.HuggingFaceTokenizer") as hf_tokenizer,
        patch(f"{_MODULE}.HybridChunker") as hybrid_chunker,
    ):
        DocumentChunker(
            tokenizer_name="custom-tokenizer",
            max_tokens=1024,
        )

    auto_tokenizer.from_pretrained.assert_called_once_with(
        "custom-tokenizer",
    )
    hf_tokenizer.assert_called_once_with(
        tokenizer=auto_tokenizer.from_pretrained.return_value,
        max_tokens=1024,
    )
    hybrid_chunker.assert_called_once_with(
        tokenizer=hf_tokenizer.return_value,
        merge_peers=True,
    )


def test_chunker_exposes_configuration(chunker):
    service, _ = chunker

    assert service.tokenizer_name == _TOKENIZER_NAME
    assert service.max_tokens == _MAX_TOKENS


def test_chunk_maps_metadata(chunker):
    service, native_chunker = chunker
    document = Mock()

    raw_chunk = make_chunk(
        text="Recovery target is 15 minutes.",
        headings=["Recovery targets"],
        pages=(1,),
    )

    native_chunker.chunk.return_value = iter([raw_chunk])
    native_chunker.contextualize.return_value = "Recovery targets\nRecovery target is 15 minutes."

    result = service.chunk(document, source="sample.pdf")

    assert result == [
        DocumentChunk(
            text="Recovery target is 15 minutes.",
            contextualized_text="Recovery targets\nRecovery target is 15 minutes.",
            source="sample.pdf",
            headings=["Recovery targets"],
            page_numbers=[1],
            chunk_index=0,
        )
    ]

    native_chunker.chunk.assert_called_once_with(dl_doc=document)
    native_chunker.contextualize.assert_called_once_with(chunk=raw_chunk)


def test_chunk_deduplicates_page_numbers(chunker):
    service, native_chunker = chunker

    native_chunker.chunk.return_value = iter([make_chunk(pages=(3, 1, 2, 1, 3))])
    native_chunker.contextualize.return_value = "Sample text"

    result = service.chunk(Mock(), source="sample.pdf")

    assert result[0].page_numbers == [1, 2, 3]


def test_chunk_handles_missing_headings(chunker):
    service, native_chunker = chunker

    native_chunker.chunk.return_value = iter([make_chunk(headings=None)])
    native_chunker.contextualize.return_value = "Sample text"

    result = service.chunk(Mock(), source="sample.pdf")

    assert result[0].headings == []


def test_chunk_assigns_sequential_indexes(chunker):
    service, native_chunker = chunker

    native_chunker.chunk.return_value = iter(
        [
            make_chunk(text="First"),
            make_chunk(text="Second"),
            make_chunk(text="Third"),
        ]
    )
    native_chunker.contextualize.side_effect = [
        "First",
        "Second",
        "Third",
    ]

    result = service.chunk(Mock(), source="sample.pdf")

    assert [chunk.chunk_index for chunk in result] == [0, 1, 2]


def test_chunk_returns_empty_list(chunker):
    service, native_chunker = chunker
    native_chunker.chunk.return_value = iter([])

    result = service.chunk(Mock(), source="sample.pdf")

    assert result == []
    native_chunker.contextualize.assert_not_called()


def test_chunk_rejects_invalid_metadata_type(chunker):
    service, native_chunker = chunker

    raw_chunk = SimpleNamespace(
        text="Sample text",
        meta=SimpleNamespace(),
    )

    native_chunker.chunk.return_value = iter([raw_chunk])

    with pytest.raises(
        TypeError,
        match="Expected DocMeta, got SimpleNamespace",
    ):
        service.chunk(Mock(), source="sample.pdf")

    native_chunker.contextualize.assert_not_called()
