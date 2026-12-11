import pytest
from docling_core.types.doc import DoclingDocument

from evidence_lens.ingestion.preparation.parser import DocumentParser

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def document(sample_pdf) -> DoclingDocument:
    parser = DocumentParser()
    return parser.parse(sample_pdf)


def test_parse_returns_docling_document(document):
    assert isinstance(document, DoclingDocument)


def test_parse_preserves_page_count(document):
    assert len(document.pages) == 2


def test_parse_preserves_text(document):
    assert "Service Recovery Policy" in document.export_to_markdown()


def test_parse_preserves_tables(document):
    assert len(document.tables) == 1
