from enum import StrEnum
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PositiveInt,
    field_validator,
    model_validator,
)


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


class GenerationEvaluationResult(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    sample_id: str = Field(min_length=1)
    category: QuestionCategory
    answer: str = Field(min_length=1)
    answerable: bool
    abstained: bool
    faithfulness: float | None = Field(default=None, ge=0.0, le=1.0)
    answer_correctness: float | None = Field(default=None, ge=-0.25, le=1.0)
    answer_relevancy: float | None = Field(default=None, ge=-1.0, le=1.0)
    abstention_accuracy: float = Field(ge=0.0, le=1.0)
    rag_duration_seconds: float = Field(ge=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_metric_consistency(self) -> Self:
        if self.abstained:
            if any(
                score is not None
                for score in (
                    self.faithfulness,
                    self.answer_correctness,
                    self.answer_relevancy,
                )
            ):
                raise ValueError("Abstained answers must not have semantic metrics")
        else:
            if self.faithfulness is None:
                raise ValueError("Non-abstained answers must have a faithfulness score")

            if self.answer_relevancy is None:
                raise ValueError("Non-abstained answers must have an answer relevancy score")

        should_have_correctness = self.answerable and not self.abstained
        has_correctness = self.answer_correctness is not None

        if should_have_correctness != has_correctness:
            raise ValueError(
                "Answer correctness must be present only for answerable, non-abstained samples"
            )

        expected_abstention = not self.answerable
        expected_accuracy = 1.0 if self.abstained == expected_abstention else 0.0

        if self.abstention_accuracy != expected_accuracy:
            raise ValueError(
                "Abstention accuracy is inconsistent with answerability and abstention"
            )

        return self


class GenerationEvaluationSummary(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    sample_count: PositiveInt
    answerable_count: int = Field(ge=0)
    answered_count: int = Field(ge=0)
    abstained_count: int = Field(ge=0)
    faithfulness_count: int = Field(ge=0)
    answer_correctness_count: int = Field(ge=0)
    answer_relevancy_count: int = Field(ge=0)

    mean_faithfulness: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_answer_correctness: float | None = Field(default=None, ge=-0.25, le=1.0)
    mean_answer_relevancy: float | None = Field(default=None, ge=-1.0, le=1.0)
    mean_abstention_accuracy: float = Field(ge=0.0, le=1.0)

    mean_rag_duration_seconds: float = Field(ge=0.0, allow_inf_nan=False)
    p50_rag_duration_seconds: float = Field(ge=0.0, allow_inf_nan=False)
    p95_rag_duration_seconds: float = Field(ge=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_summary_consistency(self) -> Self:
        if self.answered_count + self.abstained_count != self.sample_count:
            raise ValueError("Answered and abstained counts must sum to sample count")

        if self.answerable_count > self.sample_count:
            raise ValueError("Answerable count cannot exceed sample count")

        if self.faithfulness_count != self.answered_count:
            raise ValueError("Faithfulness count must equal answered count")

        if self.answer_relevancy_count != self.answered_count:
            raise ValueError("Answer relevancy count must equal answered count")

        minimum_correctness_count = max(
            0,
            self.answerable_count + self.answered_count - self.sample_count,
        )

        maximum_correctness_count = min(
            self.answerable_count,
            self.answered_count,
        )

        if not (
            minimum_correctness_count <= self.answer_correctness_count <= maximum_correctness_count
        ):
            raise ValueError(
                "Answer correctness count is inconsistent with answerable and answered counts"
            )

        metrics = [
            (
                "Faithfulness",
                self.faithfulness_count,
                self.mean_faithfulness,
            ),
            (
                "Answer correctness",
                self.answer_correctness_count,
                self.mean_answer_correctness,
            ),
            (
                "Answer relevancy",
                self.answer_relevancy_count,
                self.mean_answer_relevancy,
            ),
        ]

        for name, count, mean_score in metrics:
            if (count == 0) != (mean_score is None):
                raise ValueError(
                    f"{name} mean score must be None if and only if its metric count is zero"
                )

        return self


class EvaluationRunIdentity(BaseModel):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    evaluation_type: Literal["retrieval", "generation"]
    dataset_sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")
    sample_ids: list[str] = Field(min_length=1)
    configuration: dict[str, JsonValue]

    @field_validator("dataset_sha256")
    @classmethod
    def normalize_dataset_sha256(cls, value: str) -> str:
        return value.lower()

    @model_validator(mode="after")
    def validate_identity(self) -> Self:
        if any(not sample_id.strip() for sample_id in self.sample_ids):
            raise ValueError("sample_ids must not contain blank strings")

        if len(set(self.sample_ids)) != len(self.sample_ids):
            raise ValueError("sample_ids must be unique")

        return self


class EvaluationCheckpoint[ResultT: (RetrievalEvaluationResult, GenerationEvaluationResult)](
    BaseModel
):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    schema_version: Literal[1] = 1
    identity: EvaluationRunIdentity
    results: list[ResultT]

    @model_validator(mode="after")
    def validate_checkpoint(self) -> Self:
        expected_result_type = (
            RetrievalEvaluationResult
            if self.identity.evaluation_type == "retrieval"
            else GenerationEvaluationResult
        )

        sample_id_set = set(self.identity.sample_ids)
        seen_ids: set[str] = set()

        for result in self.results:
            if not isinstance(result, expected_result_type):
                raise ValueError(
                    f"Result type is inconsistent with evaluation type "
                    f"{self.identity.evaluation_type!r}"
                )

            if result.sample_id not in sample_id_set:
                raise ValueError(
                    f"Result sample_id {result.sample_id!r} is not in identity.sample_ids"
                )

            if result.sample_id in seen_ids:
                raise ValueError(f"Duplicate result for sample_id {result.sample_id!r}")

            seen_ids.add(result.sample_id)

        return self


class FaithfulnessVariant(StrEnum):
    STANDARD = "standard"
    QUESTION_AWARE = "question_aware"
