from pathlib import Path

from docling.document_converter import DocumentConverter
from docling_core.types.doc.document import DoclingDocument


class DocumentParser:
    def __init__(self) -> None:
        self._converter = DocumentConverter()

    def parse(self, file_path: Path) -> DoclingDocument:
        return self._converter.convert(file_path).document
