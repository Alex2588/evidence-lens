import pytest

from evidence_lens.ingestion.preparation.cache import DocumentCache
from evidence_lens.models import DocumentChunk

pytestmark = pytest.mark.integration


@pytest.fixture
def cache(tmp_path):
    instance = DocumentCache(
        cache_dir=tmp_path,
        expire_days=7,
    )

    try:
        yield instance
    finally:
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


def test_cache_expiration(tmp_path, chunks):
    cache = DocumentCache(
        cache_dir=tmp_path,
        expire_days=0,
    )

    try:
        cache.put("key", chunks)

        assert cache.get("key") is None
    finally:
        cache.close()


def test_cache_persists_across_instances(tmp_path, chunks):
    first = DocumentCache(
        cache_dir=tmp_path,
        expire_days=7,
    )

    try:
        first.put("key", chunks)
    finally:
        first.close()

    second = DocumentCache(
        cache_dir=tmp_path,
        expire_days=7,
    )

    try:
        assert second.get("key") == chunks
    finally:
        second.close()
