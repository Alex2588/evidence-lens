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
