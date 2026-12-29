from functools import lru_cache
from pathlib import Path
from typing import Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen3:30b-a3b"
    embedding_model: str = "qwen3-embedding:4b"

    # Embedding
    embedding_tokenizer: str = "Qwen/Qwen3-Embedding-4B"
    embedding_dimensions: int = Field(default=2560, ge=1)
    embedding_batch_size: int = Field(default=32, ge=1)

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "evidence_lens"

    # Document preparation
    chunk_max_tokens: int = Field(default=512, ge=1)
    max_total_file_size_mb: int = Field(default=100, ge=1)

    # Cache
    cache_dir: Path = Path("data/cache")
    cache_expire_days: int = Field(default=7, ge=1)

    # Retrieval
    retrieval_top_k: int = Field(default=5, ge=1)
    hybrid_prefetch_limit: int = Field(default=20, ge=1)

    # Generation
    llm_tokenizer: str = "Qwen/Qwen3-30B-A3B"
    llm_context_window: int = Field(default=32768, ge=1)
    llm_max_output_tokens: int = Field(default=4096, ge=1)
    context_max_tokens: int = Field(default=8192, ge=1)
    llm_temperature: float = Field(default=0.0, ge=0.0)
    llm_reasoning: bool = True

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def validate_generation_budget(self) -> Self:
        if self.context_max_tokens + self.llm_max_output_tokens >= self.llm_context_window:
            raise ValueError(
                "Retrieved context budget and maximum output tokens "
                "must leave room for prompt overhead within the LLM context window"
            )

        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
