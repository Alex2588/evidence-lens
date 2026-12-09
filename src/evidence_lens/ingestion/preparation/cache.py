import hashlib
import json
import logging
from datetime import timedelta
from pathlib import Path

from diskcache import Cache
from pydantic import TypeAdapter, ValidationError

from evidence_lens.config import get_settings
from evidence_lens.models import DocumentChunk

logger = logging.getLogger(__name__)
_DOCUMENT_PREPARATION_VERSION = 1


class DocumentCache:
    def __init__(self) -> None:
        settings = get_settings()
        self._cache = Cache(directory=settings.cache_dir)
        self._adapter = TypeAdapter(list[DocumentChunk])
        self._ttl_seconds = timedelta(days=settings.cache_expire_days).total_seconds()

    def get(self, key: str) -> list[DocumentChunk] | None:
        data = self._cache.get(key)

        if data is None:
            return None

        try:
            return self._adapter.validate_json(data)
        except ValidationError:
            logger.warning("Invalid cache entry for key %s", key)
            self._cache.delete(key)
            return None

    def put(self, key: str, chunks: list[DocumentChunk]) -> None:
        data = self._adapter.dump_json(chunks)
        self._cache.set(key, data, expire=self._ttl_seconds)

    def close(self) -> None:
        self._cache.close()


def calculate_document_hash(file_path: Path) -> str:
    with open(file_path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def generate_cache_key(document_hash: str) -> str:
    settings = get_settings()
    payload = {
        "document_hash": document_hash,
        "tokenizer": settings.embedding_tokenizer,
        "max_tokens": settings.chunk_max_tokens,
        "processing_version": _DOCUMENT_PREPARATION_VERSION,
    }
    serialized = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
