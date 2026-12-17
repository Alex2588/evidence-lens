from docling_core.transforms.chunker.doc_chunk import DocMeta
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import (
    HuggingFaceTokenizer,
)
from docling_core.types.doc.document import DoclingDocument
from transformers import AutoTokenizer

from evidence_lens.models import DocumentChunk


class DocumentChunker:
    def __init__(
        self,
        *,
        tokenizer_name: str,
        max_tokens: int,
    ) -> None:
        self._tokenizer_name = tokenizer_name
        self._max_tokens = max_tokens

        tokenizer = HuggingFaceTokenizer(
            tokenizer=AutoTokenizer.from_pretrained(tokenizer_name),
            max_tokens=max_tokens,
        )

        self._chunker = HybridChunker(tokenizer=tokenizer, merge_peers=True)

    @property
    def tokenizer_name(self) -> str:
        return self._tokenizer_name

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    def chunk(self, document: DoclingDocument, source: str) -> list[DocumentChunk]:
        chunks = self._chunker.chunk(dl_doc=document)
        enriched_chunks: list[DocumentChunk] = []

        for i, chunk in enumerate(chunks):
            meta = chunk.meta

            if not isinstance(meta, DocMeta):
                raise TypeError(f"Expected DocMeta, got {type(meta).__name__}")

            contextualized_text = self._chunker.contextualize(chunk=chunk)
            headings = meta.headings or []
            page_numbers = sorted({prov.page_no for item in meta.doc_items for prov in item.prov})
            doc_chunk = DocumentChunk(
                text=chunk.text,
                contextualized_text=contextualized_text,
                source=source,
                chunk_index=i,
                page_numbers=page_numbers,
                headings=headings,
            )
            enriched_chunks.append(doc_chunk)

        return enriched_chunks
