# EvidenceLens

EvidenceLens is a local-first document research assistant built with Retrieval-Augmented Generation (RAG). It answers questions using indexed documents, returns citations with source and page metadata, and is designed to abstain when the retrieved context cannot support an answer.

The project explores practical AI engineering, with an emphasis on grounding, reproducible evaluation, modular architecture, and explicit separation between deterministic application logic and LLM reasoning.

## Current status

The baseline RAG pipeline is implemented. The initial knowledge base consists of five AWS reliability and disaster recovery whitepapers, indexed as 901 chunks using the initial configuration.

Implemented:
- PDF parsing and structure-aware, token-budgeted chunking.
- Content-based document identity and preparation caching.
- Batched document embeddings and Qdrant persistence.
- Dense, BM25, and hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Document-scoped retrieval, context construction, and token budgeting.
- Structured answer generation, abstention, deterministic reference validation, and citation resolution.
- Centralized configuration, explicit dependency injection, and resource lifecycle management.
- Unit and integration tests, static checks, and local diagnostic scripts.

Semantic verification and systematic quality evaluation are not yet implemented. Citation validation currently ensures that references exist in the supplied context; it does not guarantee that the cited text supports every claim.

## Architecture

```mermaid
flowchart TD
    PDF[PDF documents] --> Prepare[Document preparation]
    Cache[(Preparation cache)] <--> Prepare
    Prepare --> Embed[Document embeddings]
    Embed --> Qdrant[(Qdrant)]
    Question[User question] --> QueryEmbed[Query embedding]
    QueryEmbed --> Dense[Dense retrieval]
    Question --> BM25[BM25 retrieval]
    Qdrant --> Dense
    Qdrant --> BM25
    Dense --> RRF[RRF fusion]
    BM25 --> RRF
    RRF --> Context[Context construction]
    Context --> Generate[Structured answer generation]
    Generate --> Validate[Deterministic validation]
    Validate --> Citations[Citation resolution]
    Citations --> Answer[Answer and citations]
```

Document preparation preserves document structure, contextualized text, and page provenance. Retrieval combines semantic similarity with lexical search. The generator receives selected passages with request-local identifiers; application code validates and resolves those identifiers to the original stored chunks.

## Technology stack

| Component | Technology |
| --- | --- |
| Language and dependencies | Python 3.12, uv |
| Document processing | Docling |
| Preparation cache | DiskCache |
| Embeddings | Ollama, Qwen3-Embedding-4B |
| Generation | Ollama, Qwen3-30B-A3B |
| Vector and lexical search | Qdrant |
| LLM integration | LangChain |
| Tokenization | Hugging Face Transformers |
| Configuration and models | Pydantic, pydantic-settings |
| Testing and quality | pytest, Testcontainers, Ruff, mypy |
| Local infrastructure | Docker Compose |

## Getting started

### Prerequisites

- Python 3.12 (uv can manage the Python installation)
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/)
- Docker with Docker Compose
- Sufficient memory and disk space for the configured local models

### Install dependencies

From the repository root:

```bash
uv sync
```

Create a local configuration file from the example if needed:

```bash
cp .env.example .env
```

The application also provides defaults through its settings. Never commit local credentials or the `.env` file.

### Start local infrastructure

```bash
docker compose up -d
```

Ensure Ollama is running, then download the default models:

```bash
ollama pull qwen3:30b-a3b
ollama pull qwen3-embedding:4b
```

The first run may also download Docling model assets and Hugging Face tokenizers. Offline mode is optional and should be enabled only after the required assets are available locally.

### Key settings

| Environment variable | Default |
| --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` |
| `LLM_MODEL` | `qwen3:30b-a3b` |
| `EMBEDDING_MODEL` | `qwen3-embedding:4b` |
| `QDRANT_URL` | `http://localhost:6333` |
| `QDRANT_COLLECTION` | `evidence_lens` |
| `EMBEDDING_DIMENSIONS` | `2560` |
| `CHUNK_MAX_TOKENS` | `512` |
| `RETRIEVAL_TOP_K` | `5` |
| `HYBRID_PREFETCH_LIMIT` | `20` |
| `LLM_CONTEXT_WINDOW` | `32768` |
| `LLM_MAX_OUTPUT_TOKENS` | `4096` |
| `CONTEXT_MAX_TOKENS` | `8192` |

If you change the embedding model or chunking configuration, use a separate collection or rebuild the index deliberately. Existing vectors and chunk identities may no longer be compatible.

## Document corpus

The initial corpus focuses on AWS cloud reliability and resilience:

- Reliability Pillar
- Disaster Recovery of Workloads on AWS
- Availability and Beyond
- AWS Fault Isolation Boundaries
- Advanced Multi-AZ Resilience Patterns

The [corpus manifest](evaluation/corpus.json) records source URLs, local filenames, the corpus version, and SHA-256 fingerprints.

Download each PDF from its manifest URL and save it using the specified filename under `data/documents/aws-reliability/`. The documents are not committed to the repository. The upstream `/latest/` URLs may change; if a downloaded file does not match its recorded fingerprint, do not silently replace the evaluation baseline.

Ingest the corpus into the primary knowledge base:

```bash
QDRANT_COLLECTION=evidence_lens uv run python scripts/ingest_corpus.py
```

Ask a question:

```bash
uv run python scripts/query_corpus.py "What is the difference between RTO and RPO?"
```

The default collection is the primary knowledge base, and the evaluation will use the same source corpus.

## Development utilities

Run these scripts from the repository root in trusted local environments.

| Script | Purpose |
| --- | --- |
| `scripts/smoke_rag.py` | Manually exercise ingestion, retrieval, generation, citations, and abstention with the sample document. |
| `scripts/ingest_corpus.py` | Verify all corpus fingerprints, ingest documents, and report document IDs, chunk counts, and elapsed time. |
| `scripts/query_corpus.py` | Query the selected collection without re-ingesting documents. |

Run the smoke test in a separate collection:

```bash
QDRANT_COLLECTION=evidence_lens_smoke uv run python scripts/smoke_rag.py tests/fixtures/sample.pdf
```

Select a different manifest:

```bash
uv run python scripts/ingest_corpus.py --manifest evaluation/corpus.json
```

Override the query's retrieval limit:

```bash
uv run python scripts/query_corpus.py "What does REL10-BP03 recommend?" --limit 10
```

Once the required Hugging Face assets have been downloaded, prefix commands with `HF_HUB_OFFLINE=1` if desired.

These utilities use the application services directly. They are not production user interfaces or authorization boundaries. In particular, the query script searches the selected collection without a document scope, and application startup may create or initialize collection schema.

## Testing and code quality

Run static checks:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

Run unit tests:

```bash
uv run pytest -m "not integration"
```

Run the complete test suite:

```bash
uv run pytest
```

Integration tests use real components where appropriate, including Qdrant through Testcontainers and Docling. Docker must be available for container-based tests. The smoke scripts are manual diagnostics, not substitutes for automated tests or a RAG quality benchmark.

## Project structure

```text
evidence-lens/
├── .github/                  # CI workflows
├── data/                     # Local, untracked documents and cache
├── evaluation/
│   └── corpus.json           # Versioned corpus definition
├── scripts/                  # Development utilities
├── src/evidence_lens/
│   ├── ingestion/            # Document preparation and ingestion
│   ├── retrieval/            # Embeddings, retrieval, Qdrant
│   ├── generation/           # Context, prompts, answers, citations
│   ├── bootstrap.py          # Dependency composition and lifecycle
│   ├── config.py             # Application settings
│   ├── models.py             # Domain models
│   └── pipeline.py           # RAG orchestration
├── tests/
│   ├── fixtures/
│   ├── unit/
│   └── integration/
├── .env.example
├── docker-compose.yml
├── pyproject.toml
└── uv.lock
```

## Roadmap

- Curated evaluation dataset with reference answers and evidence.
- Retrieval, generation, citation, and abstention evaluation.
- Reproducible baseline benchmarks and per-stage observability.
- Retrieval optimization and reranking.
- Semantic verification, bounded self-correction, and LangGraph orchestration.
- API, user interface, and production security and operational controls.

New retrieval and generation techniques will be introduced after establishing a measurable baseline.


## Retrieval Evaluation

EvidenceLens uses a versioned golden dataset based on five AWS reliability whitepapers, comprising 100 evaluation samples split into 70 development and 30 held-out test samples.

### Initial Retrieval Baseline

Configuration:
- Corpus: AWS Reliability v1 (901 chunks)
- Chunking: Docling HybridChunker, 512 tokens
- Embedding model: Qwen3-Embedding-4B
- Retrieval: Dense + BM25 with Reciprocal Rank Fusion
- Prefetch limit: 20
- Top K: 5
- Reranking: None
- Evaluation split: development
- Evaluated samples: 61 of 70

| Metric | Baseline |
|---|---:|
| Page Precision@5 | 0.1943 |
| Page Recall@5 | 0.8716 |
| MRR@5 | 0.7855 |
| Mean retrieval latency | 86.33 ms |
| P50 retrieval latency | 68.19 ms |
| P95 retrieval latency | 75.89 ms |

Page-based metrics measure reference-page matching rather than semantic relevance. Latency measurements include the initial request, which may incur warm-up overhead.

### Running Retrieval Evaluation

```bash
uv run --group evaluation python -m scripts.evaluate_retrieval \
  --k 5 \
  --output data/evaluation/baseline-hybrid-k5.json
```

The development dataset is used for iterative optimization. The held-out test dataset is reserved for independent evaluation of selected configurations.

## License

See [LICENSE](LICENSE) for the application source code license. The AWS documents are external source material and retain their own licensing and attribution requirements.
