from unittest.mock import patch

import pytest

from evidence_lens.config import Settings
from evidence_lens.ingestion.preparation.cache import DocumentCache
from evidence_lens.models import DocumentChunk

pytestmark = pytest.mark.integration


@pytest.fixture
def cache(tmp_path):
    settings = Settings(cache_dir=tmp_path)

    with patch(
        "evidence_lens.ingestion.preparation.cache.get_settings",
        return_value=settings,
    ):
        instance = DocumentCache()
        yield instance
        instance.close()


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


def test_cache_miss(cache):
    assert cache.get("unknown") is None


def test_cache_round_trip(cache, chunks):
    cache.put("key", chunks)

    assert cache.get("key") == chunks


def test_cache_overwrites_entry(cache, chunks):
    cache.put("key", chunks)
    cache.put("key", [])

    assert cache.get("key") == []


def test_cache_preserves_empty_list(cache):
    cache.put("key", [])

    assert cache.get("key") == []


def test_cache_handles_invalid_entry(cache):
    cache._cache.set("key", b"invalid json")

    assert cache.get("key") is None
    assert "key" not in cache._cache


def test_cache_expiration(cache, chunks):
    cache._ttl_seconds = 0

    cache.put("key", chunks)

    assert cache.get("key") is None


def test_cache_persists_across_instances(tmp_path, chunks):
    settings = Settings(cache_dir=tmp_path)

    with patch(
        "evidence_lens.ingestion.preparation.cache.get_settings",
        return_value=settings,
    ):
        first = DocumentCache()
        try:
            first.put("key", chunks)
        finally:
            first.close()

        second = DocumentCache()
        try:
            assert second.get("key") == chunks
        finally:
            second.close()
