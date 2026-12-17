from unittest.mock import call, patch

import pytest

from evidence_lens.retrieval.embeddings import EmbeddingService

_MODULE = "evidence_lens.retrieval.embeddings"
_MODEL = "test-embedding-model"
_BASE_URL = "http://localhost:11434"
_BATCH_SIZE = 2


@pytest.fixture
def service():
    with patch(f"{_MODULE}.OllamaEmbeddings", autospec=True) as embeddings_class:
        instance = EmbeddingService(
            model=_MODEL,
            base_url=_BASE_URL,
            batch_size=_BATCH_SIZE,
        )

        yield instance, embeddings_class.return_value


def test_service_initializes_provider_with_supplied_configuration():
    with patch(f"{_MODULE}.OllamaEmbeddings", autospec=True) as embeddings_class:
        EmbeddingService(
            model="custom-embedding-model",
            base_url="http://localhost:12345",
            batch_size=4,
        )

    embeddings_class.assert_called_once_with(
        model="custom-embedding-model",
        base_url="http://localhost:12345",
    )


@pytest.mark.parametrize("batch_size", [0, -1, -10])
def test_service_rejects_invalid_batch_size(batch_size):
    with (
        patch(f"{_MODULE}.OllamaEmbeddings", autospec=True) as embeddings_class,
        pytest.raises(ValueError, match="Embedding batch size must be at least 1"),
    ):
        EmbeddingService(
            model=_MODEL,
            base_url=_BASE_URL,
            batch_size=batch_size,
        )

    embeddings_class.assert_not_called()


def test_embed_documents_preserves_order(service):
    instance, provider = service

    provider.embed_documents.side_effect = [
        [[0.1], [0.2]],
        [[0.3]],
    ]

    result = instance.embed_documents(["First", "Second", "Third"])

    assert result == [[0.1], [0.2], [0.3]]

    assert provider.embed_documents.call_args_list == [
        call(["First", "Second"]),
        call(["Third"]),
    ]


def test_embed_documents_handles_empty_list(service):
    instance, provider = service

    assert instance.embed_documents([]) == []

    provider.embed_documents.assert_not_called()


@pytest.mark.parametrize("text", ["", "   ", "\n"])
def test_embed_documents_rejects_blank_text(service, text):
    instance, provider = service

    with pytest.raises(ValueError, match="Document texts must not be empty"):
        instance.embed_documents(["First", "Second", text])

    provider.embed_documents.assert_not_called()


def test_embed_documents_rejects_count_mismatch(service):
    instance, provider = service

    provider.embed_documents.return_value = [[0.1]]

    with pytest.raises(RuntimeError, match="Embedding count does not match"):
        instance.embed_documents(["First", "Second"])


def test_embed_query_applies_instruction(service):
    instance, provider = service

    provider.embed_query.return_value = [0.1, 0.2]

    result = instance.embed_query("What is the recovery target?")

    assert result == [0.1, 0.2]

    provider.embed_query.assert_called_once_with(
        "Instruct: Given a question, retrieve relevant passages "
        "that answer the question.\n"
        "Query: What is the recovery target?"
    )


@pytest.mark.parametrize("query", ["", "   ", "\n"])
def test_embed_query_rejects_blank_query(service, query):
    instance, provider = service

    with pytest.raises(ValueError, match="Empty query provided"):
        instance.embed_query(query)

    provider.embed_query.assert_not_called()


def test_embed_documents_propagates_provider_error(service):
    instance, provider = service

    provider.embed_documents.side_effect = RuntimeError("Provider unavailable")

    with pytest.raises(RuntimeError, match="Provider unavailable"):
        instance.embed_documents(["Sample text"])
