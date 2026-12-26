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
- Versioned evaluation dataset with reference answers and evidence.
- Deterministic and LLM-based retrieval evaluation, evaluator calibration, and a version-controlled retrieval baseline.

Generation and citation quality evaluation, runtime semantic verification, and bounded self-correction are not yet implemented. Citation validation currently ensures that references exist in the supplied context; it does not guarantee that the cited text supports every claim.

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
| Evaluation | Ragas, OpenAI-compatible Ollama API |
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

The default collection is the primary knowledge base. Retrieval evaluation uses the same versioned source corpus.

## Retrieval evaluation

EvidenceLens uses a versioned golden dataset based on five AWS reliability whitepapers. The dataset contains 100 samples, split into 70 development and 30 held-out test samples. Reference evidence is annotated by source, physical PDF page number, and supporting text rather than by chunk identifier.

The development dataset is used for iterative optimization. The held-out test dataset is reserved for independent evaluation of selected configurations.

### Metrics

| Metric | Implementation | Purpose |
| --- | --- | --- |
| Page Precision@K | Ragas IDBasedContextPrecision | Fraction of distinct retrieved pages matching annotated reference pages |
| Page Recall@K | Ragas IDBasedContextRecall | Fraction of annotated reference pages retrieved |
| MRR@K | Deterministic | Reciprocal rank of the first chunk matching a reference page |
| Context Precision | Ragas ContextPrecision | Rank-aware semantic usefulness of the retrieved passages |
| Context Recall | Ragas ContextRecall | Judge-assessed coverage of the reference answer by retrieved evidence |

Page-level metrics are computed over unique source/page identifiers from the top K retrieved chunks, not over individual chunks or exactly K pages. Context Precision and Context Recall require an LLM judge and are optional.

Samples without reference evidence are excluded from retrieval evaluation. They remain part of the golden dataset for future abstention and generation evaluation.

### Retrieval baseline

The current [comprehensive retrieval baseline](evaluation/baselines/aws-reliability-v1-hybrid-k5.json) contains both deterministic and semantic scores from the same evaluation run.

| Parameter | Value |
| --- | --- |
| Corpus | AWS Reliability v1 |
| Documents | 5 |
| Indexed chunks | 901 |
| Chunking | Docling HybridChunker, 512 tokens |
| Embedding model | qwen3-embedding:4b |
| Retrieval | Dense + BM25 with Reciprocal Rank Fusion |
| Hybrid prefetch limit | 20 |
| Top K | 5 |
| Reranking | None |
| Dataset split | Development |
| Total samples | 70 |
| Evaluated samples | 61 |
| Skipped samples | 9 |
| Evaluator model | qwen3:30b-a3b |
| Evaluator context window | 32768 |
| Evaluator temperature | 0.0 |
| Evaluator maximum output tokens | 4096 |
| Ragas version | 0.4.4 |

| Metric | Baseline |
| --- | ---: |
| Page Precision@5 | 0.1950 |
| Page Recall@5 | 0.8716 |
| MRR@5 | 0.7801 |
| Context Precision | 0.8934 |
| Context Recall | 0.9781 |
| Mean retrieval latency | 114.94 ms |
| P50 retrieval latency | 92.92 ms |
| P95 retrieval latency | 104.11 ms |

Scores are averaged across eligible samples. Retrieval latency includes the initial request, which may incur warm-up overhead, and excludes LLM-based metric calculation.

#### Results by question category

| Category | Samples | Page Precision | Page Recall | MRR | Context Precision | Context Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Factual | 17 | 0.181 | 0.941 | 0.735 | 0.871 | 1.000 |
| Semantic | 14 | 0.142 | 0.929 | 0.857 | 0.900 | 1.000 |
| Intra-document | 10 | 0.294 | 0.867 | 0.883 | 0.943 | 0.950 |
| Cross-document | 10 | 0.213 | 0.750 | 0.675 | 0.867 | 0.967 |
| Comparative | 7 | 0.232 | 1.000 | 0.929 | 0.870 | 1.000 |
| Adversarial | 3 | 0.048 | 0.333 | 0.333 | 0.967 | 0.833 |

Category results are descriptive; small groups, particularly adversarial samples, are not sufficient for broad reliability or security conclusions.

### Running retrieval evaluation

Install the optional evaluation dependencies:

```bash
uv sync --locked --group evaluation
```

Ensure that the corpus has been indexed and the configured local retrieval services are running.

Run deterministic evaluation without an LLM judge:

```bash
QDRANT_COLLECTION=evidence_lens \
uv run --group evaluation python -m scripts.evaluate_retrieval \
  --dataset evaluation/datasets/aws-reliability/v1/dev.jsonl \
  --k 5 \
  --output data/evaluation/retrieval-hybrid-k5.json
```

To include semantic metrics, enable `--semantic`. Configure the evaluator using the `EVALUATION_JUDGE_*` settings in `.env.example`. For the recorded baseline, configure Ollama to use a 32768-token context window and verify the allocated context using `ollama ps` during inference.

```bash
QDRANT_COLLECTION=evidence_lens \
uv run --group evaluation python -m scripts.evaluate_retrieval \
  --dataset evaluation/datasets/aws-reliability/v1/dev.jsonl \
  --k 5 \
  --semantic \
  --output data/evaluation/retrieval-hybrid-k5-semantic.json
```

Semantic evaluation runs sequentially and may take considerably longer than deterministic evaluation. The current CLI saves the report after successful completion; checkpointing and resume support are planned. By default, semantic fields are null when no judge is used.

Store exploratory reports under the local data directory. Keep selected, reviewed benchmark reports in `evaluation/baselines/`, with one comprehensive baseline per benchmark configuration. Previous baseline revisions remain available in Git history.

### Evaluator calibration

Before a full semantic benchmark, check the judge's connectivity, structured output, and metric behavior:

```bash
uv run --group evaluation python -m scripts.smoke_evaluator
uv run --group evaluation python -m scripts.calibrate_retrieval_metrics
```

The initial judge passed all five controlled calibration cases, covering complete, partial, and irrelevant evidence as well as changes in relevance ranking. Selected development samples were also inspected to identify limitations in real-data relevance and attribution judgments.

Re-run calibration when changing the judge model, inference configuration, evaluation prompts, or Ragas version. These checks are manual diagnostics, not part of routine CI and not a comprehensive measure of judge accuracy.

### Known limitations

- Page-level metrics may undercount legitimate alternative evidence not included in the reference annotations. A matching page does not necessarily contain sufficient supporting text.
- Page Precision and Context Precision measure different properties and should not be directly compared as equivalent precision scores.
- Context Precision rewards relevance ranking, not the proportion of relevant retrieved passages. Irrelevant trailing passages may not reduce the score.
- LLM-based relevance judgments can produce false positives.
- Context Recall depends on LLM statement decomposition and attribution; compound statements may receive full credit even when individual claims are not supported.
- Semantic scores are judge-based estimates, not verified ground truth. Retrieval evaluation does not measure generated answer correctness, citation support, or abstention behavior.
- The baseline uses the development dataset and should not be interpreted as held-out test performance.

## Development utilities

Run these scripts from the repository root in trusted local environments.

| Script | Purpose |
| --- | --- |
| `scripts/smoke_rag.py` | Manually exercise ingestion, retrieval, generation, citations, and abstention with the sample document. |
| `scripts/ingest_corpus.py` | Verify all corpus fingerprints, ingest documents, and report document IDs, chunk counts, and elapsed time. |
| `scripts/query_corpus.py` | Query the selected collection without re-ingesting documents. |
| `scripts/evaluate_retrieval.py` | Evaluate retrieval against the golden dataset, optionally including LLM-based metrics. |
| `scripts/smoke_evaluator.py` | Check evaluator connectivity and structured-output behavior. |
| `scripts/calibrate_retrieval_metrics.py` | Check semantic retrieval metric behavior against controlled examples. |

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

Install development and evaluation dependencies before running checks:

```bash
uv sync --locked --dev --group evaluation
```

Run static checks:

```bash
uv run --group evaluation ruff check .
uv run --group evaluation ruff format --check .
uv run --group evaluation mypy
```

Run unit tests:

```bash
uv run --group evaluation pytest tests/unit -v
```

Run the complete test suite:

```bash
uv run --group evaluation pytest
```

Integration tests use real components where appropriate, including Qdrant through Testcontainers and Docling. Docker must be available for container-based tests. The smoke scripts are manual diagnostics, not substitutes for automated tests or a RAG quality benchmark.

## Project structure

```text
evidence-lens/
├── .github/                  # CI workflows
├── data/                     # Local, untracked documents and cache
├── evaluation/
│   ├── baselines/            # Version-controlled benchmark results
│   ├── datasets/             # Development and held-out test datasets
│   ├── metrics/              # Retrieval quality metrics
│   ├── aggregation.py        # Overall and category-level summaries
│   ├── config.py             # Evaluation settings
│   ├── corpus.json           # Versioned corpus definition
│   ├── dataset.py            # Dataset loading and validation
│   ├── llm.py                # Evaluator lifecycle
│   ├── models.py             # Evaluation data models
│   └── runner.py             # Evaluation orchestration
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

- Generation, citation, and abstention evaluation.
- Resumable evaluation, incremental checkpoints, and per-stage observability.
- Reproducible generation and end-to-end quality benchmarks.
- Retrieval optimization and reranking.
- Semantic verification, bounded self-correction, and LangGraph orchestration.
- API, user interface, and production security and operational controls.

New retrieval and generation techniques will be introduced and evaluated against the established baseline.

## License

See [LICENSE](LICENSE) for the application source code license. The AWS documents are external source material and retain their own licensing and attribution requirements.
