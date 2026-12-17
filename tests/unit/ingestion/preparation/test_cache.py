import hashlib
from unittest.mock import patch

from evidence_lens.ingestion.preparation.cache import (
    calculate_document_hash,
    generate_cache_key,
)

_TOKENIZER = "test-tokenizer"
_MAX_TOKENS = 512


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


def test_cache_key_is_deterministic():
    first = generate_cache_key(
        "hash",
        tokenizer=_TOKENIZER,
        max_tokens=_MAX_TOKENS,
    )
    second = generate_cache_key(
        "hash",
        tokenizer=_TOKENIZER,
        max_tokens=_MAX_TOKENS,
    )

    assert first == second


def test_cache_key_changes_with_document_hash():
    first = generate_cache_key(
        "hash1",
        tokenizer=_TOKENIZER,
        max_tokens=_MAX_TOKENS,
    )
    second = generate_cache_key(
        "hash2",
        tokenizer=_TOKENIZER,
        max_tokens=_MAX_TOKENS,
    )

    assert first != second


def test_cache_key_changes_with_tokenizer():
    first = generate_cache_key(
        "hash",
        tokenizer=_TOKENIZER,
        max_tokens=_MAX_TOKENS,
    )
    second = generate_cache_key(
        "hash",
        tokenizer="another-tokenizer",
        max_tokens=_MAX_TOKENS,
    )

    assert first != second


def test_cache_key_changes_with_chunk_size():
    first = generate_cache_key(
        "hash",
        tokenizer=_TOKENIZER,
        max_tokens=_MAX_TOKENS,
    )
    second = generate_cache_key(
        "hash",
        tokenizer=_TOKENIZER,
        max_tokens=1024,
    )

    assert first != second


def test_cache_key_changes_with_preparation_version():
    first = generate_cache_key(
        "hash",
        tokenizer=_TOKENIZER,
        max_tokens=_MAX_TOKENS,
    )

    with patch(
        "evidence_lens.ingestion.preparation.cache._DOCUMENT_PREPARATION_VERSION",
        new=999,
    ):
        second = generate_cache_key(
            "hash",
            tokenizer=_TOKENIZER,
            max_tokens=_MAX_TOKENS,
        )

    assert first != second


def test_cache_key_preserves_original_format():
    original_payload = (
        '{"document_hash": "hash", '
        '"max_tokens": 512, '
        '"processing_version": 1, '
        '"tokenizer": "test-tokenizer"}'
    )
    expected = hashlib.sha256(original_payload.encode("utf-8")).hexdigest()

    with patch(
        "evidence_lens.ingestion.preparation.cache._DOCUMENT_PREPARATION_VERSION",
        new=1,
    ):
        actual = generate_cache_key(
            "hash",
            tokenizer=_TOKENIZER,
            max_tokens=_MAX_TOKENS,
        )

    assert actual == expected
