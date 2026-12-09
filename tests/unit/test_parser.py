from pathlib import Path
from unittest.mock import patch

import pytest

from evidence_lens.ingestion.preparation.parser import DocumentParser


@pytest.fixture
def converter():
    with patch("evidence_lens.ingestion.preparation.parser.DocumentConverter") as converter_class:
        yield converter_class.return_value


def test_parse_returns_document(converter):
    file_path = Path("sample.pdf")
    expected_document = converter.convert.return_value.document
    parser = DocumentParser()

    result = parser.parse(file_path)

    assert result is expected_document
    converter.convert.assert_called_once_with(file_path)


def test_parse_propagates_conversion_error(converter):
    file_path = Path("sample.pdf")
    converter.convert.side_effect = RuntimeError("Conversion failed")
    parser = DocumentParser()

    with pytest.raises(RuntimeError, match="Conversion failed"):
        parser.parse(file_path)
