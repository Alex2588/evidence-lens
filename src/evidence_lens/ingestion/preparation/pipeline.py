from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from evidence_lens.ingestion.preparation.cache import (
    DocumentCache,
    calculate_document_hash,
    generate_cache_key,
)
from evidence_lens.ingestion.preparation.chunker import DocumentChunker
from evidence_lens.ingestion.preparation.parser import DocumentParser
from evidence_lens.models import PreparedDocument


class DocumentPreparationPipeline:
    def __init__(
        self,
        parser: DocumentParser,
        chunker: DocumentChunker,
        cache: DocumentCache,
    ) -> None:
        self._parser = parser
        self._chunker = chunker
        self._cache = cache

    def prepare(self, file_path: Path) -> PreparedDocument:
        self._validate_file(file_path=file_path)

        content_hash = calculate_document_hash(file_path=file_path)
        document_id = uuid5(NAMESPACE_URL, content_hash)
        source = file_path.name

        key = generate_cache_key(
            document_hash=content_hash,
            tokenizer=self._chunker.tokenizer_name,
            max_tokens=self._chunker.max_tokens,
        )

        cached_chunks = self._cache.get(key=key)

        if cached_chunks is not None:
            chunks = [chunk.model_copy(update={"source": source}) for chunk in cached_chunks]
        else:
            parsed_document = self._parser.parse(file_path=file_path)
            chunks = self._chunker.chunk(document=parsed_document, source=source)
            self._cache.put(key=key, chunks=chunks)

        return PreparedDocument(
            document_id=document_id, content_hash=content_hash, source=source, chunks=chunks
        )

    def _validate_file(self, file_path: Path) -> None:
        if not file_path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")

        if not file_path.is_file():
            raise ValueError(f"Not a regular file: {file_path}")

        if file_path.stat().st_size == 0:
            raise ValueError(f"Document is empty: {file_path}")
