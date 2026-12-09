import hashlib
from unittest.mock import patch

import pytest

from evidence_lens.config import Settings
from evidence_lens.ingestion.preparation.cache import (
    calculate_document_hash,
    generate_cache_key,
)


@pytest.fixture
def settings():
    settings = Settings(
        embedding_tokenizer="Qwen/Qwen3-Embedding-4B",
        chunk_max_tokens=512,
    )

    with patch(
        "evidence_lens.ingestion.preparation.cache.get_settings",
        return_value=settings,
    ):
        yield settings


def test_calculate_document_hash(tmp_path):
    content = b"Sample document"
    file_path = tmp_path / "sample.txt"
    file_path.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()

    assert calculate_document_hash(file_path) == expected


def test_document_hash_is_independent_of_filename(tmp_path):
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"

    first.write_bytes(b"Sample document")
    second.write_bytes(b"Sample document")

    assert calculate_document_hash(first) == calculate_document_hash(second)


def test_document_hash_changes_with_content(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_bytes(b"Original content")

    original_hash = calculate_document_hash(file_path)

    file_path.write_bytes(b"Updated content")

    assert calculate_document_hash(file_path) != original_hash


def test_cache_key_is_deterministic(settings):
    assert generate_cache_key("hash") == generate_cache_key("hash")


def test_cache_key_changes_with_document_hash(settings):
    assert generate_cache_key("hash1") != generate_cache_key("hash2")


def test_cache_key_changes_with_tokenizer(settings):
    original_key = generate_cache_key("hash")

    settings.embedding_tokenizer = "another-tokenizer"

    assert generate_cache_key("hash") != original_key


def test_cache_key_changes_with_chunk_size(settings):
    original_key = generate_cache_key("hash")

    settings.chunk_max_tokens = 1024

    assert generate_cache_key("hash") != original_key


def test_cache_key_changes_with_preparation_version(settings):
    original_key = generate_cache_key("hash")

    with patch(
        "evidence_lens.ingestion.preparation.cache._DOCUMENT_PREPARATION_VERSION",
        new=999,
    ):
        assert generate_cache_key("hash") != original_key


def test_cache_key_is_independent_of_ttl(settings):
    original_key = generate_cache_key("hash")

    settings.cache_expire_days += 1

    assert generate_cache_key("hash") == original_key
