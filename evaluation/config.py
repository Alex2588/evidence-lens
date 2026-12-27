from typing import Literal, Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class EvaluationSettings(BaseSettings):
    judge_model: str = Field(default="qwen3:30b-a3b", min_length=1)
    judge_base_url: str = Field(default="http://localhost:11434", min_length=1)
    judge_temperature: float = Field(default=0.0, ge=0.0)
    judge_context_window: int = Field(default=32768, ge=1)
    judge_max_output_tokens: int = Field(default=8192, ge=1)
    embedding_model: str = Field(
        default="qwen3-embedding:4b",
        min_length=1,
    )
    embedding_base_url: str = Field(
        default="http://localhost:11434",
        min_length=1,
    )
    judge_reasoning_effort: Literal["none", "low", "medium", "high"] | None = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="EVALUATION_",
        extra="ignore",
    )

    @model_validator(mode="after")
    def validate_generation_budget(self) -> Self:
        if self.judge_max_output_tokens >= self.judge_context_window:
            raise ValueError("Judge maximum output tokens must be smaller than the context window")

        return self
