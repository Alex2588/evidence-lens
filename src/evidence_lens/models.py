from uuid import UUID

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    text: str = Field(min_length=1, description="Original chunk content")
    contextualized_text: str = Field(
        min_length=1, description="Content enriched with headings for embedding"
    )
    source: str = Field(min_length=1, description="Source document identifier")
    chunk_index: int = Field(ge=0, description="Position within the document")
    page_numbers: list[int] = Field(description="Page provenance for citations")
    headings: list[str] = Field(description="Section hierarchy")


class PreparedDocument(BaseModel):
    document_id: UUID = Field(description="Unique identifier of the document")
    content_hash: str = Field(
        min_length=64,
        max_length=64,
        description="SHA-256 hash of the original document content",
    )
    source: str = Field(
        min_length=1,
        description="Human-readable source document name",
    )
    chunks: list[DocumentChunk] = Field(
        description="Ordered document chunks with content and provenance metadata"
    )


class SearchResult(BaseModel):
    chunk_id: UUID = Field(description="Unique identifier of the retrieved chunk")
    document_id: UUID = Field(description="Identifier of the parent document")
    chunk: DocumentChunk = Field(description="Retrieved document chunk with provenance metadata")
    score: float = Field(description="Relevance score assigned by the retrieval strategy")


class DocumentIngestionResult(BaseModel):
    document_id: UUID = Field(
        description="Unique identifier of the document",
    )
    source: str = Field(
        min_length=1,
        description="Human-readable source document name",
    )
    chunk_count: int = Field(
        ge=0,
        description="Number of chunks successfully persisted",
    )


class RetrievalOptions(BaseModel):
    limit: int = Field(
        ge=1,
        description="Maximum number of retrieved chunks",
    )
    document_ids: list[UUID] | None = Field(
        default=None,
        description=(
            "Restrict retrieval to the specified documents. "
            "None searches all documents; an empty list matches no documents."
        ),
    )


class ContextPassage(BaseModel):
    passage_id: str = Field(
        pattern=r"^P[1-9][0-9]*$",
        description="Request-local identifier for a context passage.",
    )
    search_result: SearchResult


class RetrievedContext(BaseModel):
    passages: list[ContextPassage]


class GeneratedAnswer(BaseModel):
    answer: str = Field(
        min_length=1,
        description="Answer based on the supplied context.",
    )
    passage_ids: list[str] = Field(
        description="Identifiers of context passages cited by the answer.",
    )
    abstained: bool = Field(
        description="Whether the supplied context was insufficient to answer.",
    )


class AnswerResult(BaseModel):
    answer: str = Field(
        min_length=1,
        description="Generated answer or explanation of insufficient context.",
    )
    citations: list[ContextPassage] = Field(
        description="Resolved context passages cited by the generated answer.",
    )
    abstained: bool = Field(
        description="Whether the system abstained due to insufficient context.",
    )
