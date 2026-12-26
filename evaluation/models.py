from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator


class QuestionCategory(StrEnum):
    FACTUAL = "factual"
    SEMANTIC = "semantic"
    INTRA_DOCUMENT = "intra_document"
    CROSS_DOCUMENT = "cross_document"
    COMPARATIVE = "comparative"
    UNANSWERABLE = "unanswerable"
    ADVERSARIAL = "adversarial"


class ReferenceEvidence(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    source: str = Field(min_length=1)
    page_numbers: list[PositiveInt] = Field(min_length=1)
    text: str = Field(min_length=1)


class EvaluationSample(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    reference_answer: str | None = Field(min_length=1)
    reference_evidence: list[ReferenceEvidence]
    category: QuestionCategory

    @model_validator(mode="after")
    def _check_answer_evidence_consistency(self) -> Self:
        has_answer = self.reference_answer is not None
        has_evidence = bool(self.reference_evidence)

        if has_answer and not has_evidence:
            raise ValueError("reference_answer is present but reference_evidence is empty")
        if not has_answer and has_evidence:
            raise ValueError("reference_evidence is non-empty but reference_answer is None")
        if self.category is QuestionCategory.UNANSWERABLE and has_answer:
            raise ValueError("UNANSWERABLE samples must have reference_answer=None")
        if not has_answer and self.category not in {
            QuestionCategory.UNANSWERABLE,
            QuestionCategory.ADVERSARIAL,
        }:
            raise ValueError(
                "Only UNANSWERABLE and ADVERSARIAL samples may have reference_answer=None"
            )
        return self


class RetrievalEvaluationResult(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    sample_id: str = Field(min_length=1)
    category: QuestionCategory
    page_precision: float = Field(ge=0.0, le=1.0)
    page_recall: float = Field(ge=0.0, le=1.0)
    reciprocal_rank: float = Field(ge=0.0, le=1.0)
    retrieval_duration_seconds: float = Field(ge=0.0)
    context_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    context_recall: float | None = Field(default=None, ge=0.0, le=1.0)


class RetrievalEvaluationSummary(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    sample_count: PositiveInt
    mean_page_precision: float = Field(ge=0.0, le=1.0)
    mean_page_recall: float = Field(ge=0.0, le=1.0)
    mean_reciprocal_rank: float = Field(ge=0.0, le=1.0)
    mean_retrieval_duration_seconds: float = Field(ge=0.0)
    p50_retrieval_duration_seconds: float = Field(ge=0.0)
    p95_retrieval_duration_seconds: float = Field(ge=0.0)
    mean_context_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_context_recall: float | None = Field(default=None, ge=0.0, le=1.0)
