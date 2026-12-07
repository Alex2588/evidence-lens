from itertools import batched

from langchain_ollama import OllamaEmbeddings

from evidence_lens.config import get_settings


class EmbeddingService:
    _QUERY_INSTRUCTION = "Given a question, retrieve relevant passages that answer the question."

    def __init__(self) -> None:
        settings = get_settings()
        self._embeddings = OllamaEmbeddings(
            model=settings.embedding_model, base_url=settings.ollama_base_url
        )
        self._batch_size = settings.embedding_batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if any(not text.strip() for text in texts):
            raise ValueError("Document texts must not be empty")

        embeddings: list[list[float]] = []

        for batch in batched(texts, self._batch_size):
            batch_embeddings = self._embeddings.embed_documents(list(batch))

            if len(batch_embeddings) != len(batch):
                raise RuntimeError("Embedding count does not match input count")

            embeddings.extend(batch_embeddings)

        return embeddings

    def embed_query(self, query: str) -> list[float]:
        if not query.strip():
            raise ValueError("Empty query provided")

        formatted_query = f"Instruct: {self._QUERY_INSTRUCTION}\nQuery: {query}"
        return self._embeddings.embed_query(formatted_query)
