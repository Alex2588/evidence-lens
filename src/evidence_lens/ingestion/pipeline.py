from pathlib import Path

from evidence_lens.ingestion.cache import (
    DocumentCache,
    calculate_document_hash,
    generate_cache_key,
)
from evidence_lens.ingestion.chunker import DocumentChunker
from evidence_lens.ingestion.parser import DocumentParser
from evidence_lens.models import DocumentChunk


class IngestionPipeline:
    def __init__(self) -> None:
        self._parser = DocumentParser()
        self._chunker = DocumentChunker()
        self._cache = DocumentCache()

    def process(self, file_path: Path) -> list[DocumentChunk]:
        self._validate_file(file_path=file_path)

        document_hash = calculate_document_hash(file_path=file_path)
        key = generate_cache_key(document_hash=document_hash)
        cached_chunks = self._cache.get(key=key)

        if cached_chunks is not None:
            return [chunk.model_copy(update={"source": file_path.name}) for chunk in cached_chunks]

        parsed_document = self._parser.parse(file_path=file_path)
        chunks = self._chunker.chunk(document=parsed_document, source=file_path.name)
        self._cache.put(key=key, chunks=chunks)
        return chunks

    def close(self) -> None:
        self._cache.close()

    def _validate_file(self, file_path: Path) -> None:
        if not file_path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")

        if not file_path.is_file():
            raise ValueError(f"Not a regular file: {file_path}")

        if file_path.stat().st_size == 0:
            raise ValueError(f"Document is empty: {file_path}")
