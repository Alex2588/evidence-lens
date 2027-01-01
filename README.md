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
- End-to-end RAG execution with generation quality metrics, abstention accuracy, and generation evaluator calibration.
- Resumable retrieval and generation evaluation with per-sample checkpoints, atomic persistence, run identity validation, and progress reporting.

Citation quality evaluation, runtime semantic verification, and bounded self-correction are not yet implemented. Generation evaluation and checkpoint resumption are implemented and smoke-tested; a full generation baseline is pending evaluator selection and benchmarking. Citation validation currently ensures that references exist in the supplied context; it does not guarantee that the cited text supports every claim.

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
| `LLM_TEMPERATURE` | `0.0` |
| `EVALUATION_JUDGE_MODEL` | `qwen3:30b-a3b` |
| `EVALUATION_JUDGE_BASE_URL` | `http://localhost:11434` |
| `EVALUATION_JUDGE_TEMPERATURE` | `0.0` |
| `EVALUATION_JUDGE_CONTEXT_WINDOW` | `32768` |
| `EVALUATION_JUDGE_MAX_OUTPUT_TOKENS` | `8192` |
| `EVALUATION_JUDGE_REASONING_EFFORT` | Unset (provider default) |
| `EVALUATION_EMBEDDING_MODEL` | `qwen3-embedding:4b` |
| `EVALUATION_EMBEDDING_BASE_URL` | `http://localhost:11434` |

The evaluator uses separate settings from the answer generator. Leave the optional reasoning effort unset for the calibrated judge configuration. The evaluator's configured context window must also be reflected in the Ollama runtime; verify the actual allocation with `ollama ps`.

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

### Dataset versioning

- `v1` — Original development and held-out test datasets.
- `v2` — Revised development dataset with improved reference answers
  and question specificity. Preserves sample IDs, categories,
  reference evidence, and abstention labels.

The held-out test dataset remains unchanged in v1.

### Metrics

| Metric | Implementation | Purpose |
| --- | --- | --- |
| Page Precision@K | Ragas IDBasedContextPrecision | Fraction of distinct retrieved pages matching annotated reference pages |
| Page Recall@K | Ragas IDBasedContextRecall | Fraction of annotated reference pages retrieved |
| MRR@K | Deterministic | Reciprocal rank of the first chunk matching a reference page |
| Context Precision | Ragas ContextPrecision | Rank-aware semantic usefulness of the retrieved passages |
| Context Recall | Ragas ContextRecall | Judge-assessed coverage of the reference answer by retrieved evidence |

Page-level metrics are computed over unique source/page identifiers from the top K retrieved chunks, not over individual chunks or exactly K pages. Context Precision and Context Recall require an LLM judge and are optional.

Samples without reference evidence are excluded from retrieval evaluation. They remain part of the golden dataset and are included in generation evaluation to measure abstention behavior.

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
  --dataset evaluation/datasets/aws-reliability/v2/dev.jsonl \
  --k 5 \
  --output data/evaluation/retrieval-hybrid-k5.json
```

To include semantic metrics, enable `--semantic`. Configure the evaluator using the `EVALUATION_JUDGE_*` settings in `.env.example`. For the recorded baseline, configure Ollama to use a 32768-token context window and verify the allocated context using `ollama ps` during inference. The historical baseline used a 4096-token judge output limit; override the current 8192-token default when reproducing it. Leave reasoning effort unset.

```bash
QDRANT_COLLECTION=evidence_lens \
EVALUATION_JUDGE_MAX_OUTPUT_TOKENS=4096 \
uv run --group evaluation python -m scripts.evaluate_retrieval \
  --dataset evaluation/datasets/aws-reliability/v2/dev.jsonl \
  --k 5 \
  --semantic \
  --output data/evaluation/retrieval-hybrid-k5-semantic.json
```

Semantic evaluation runs sequentially and may take considerably longer than deterministic evaluation. Use the optional checkpointing workflow described below to preserve completed samples. Final reports are exported after successful completion. Semantic fields are null when no judge is used.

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

## Generation evaluation

Generation evaluation executes the complete RAG pipeline once per sample and scores the generated answer using the exact context supplied to the answer generator. It measures downstream answer quality and abstention, rather than recalculating retrieval metrics. Run retrieval evaluation separately to diagnose retrieval performance.

### Metrics

| Metric | Implementation | Purpose |
| --- | --- | --- |
| Faithfulness | Ragas Faithfulness | Fraction of generated claims supported by the supplied context |
| Answer Correctness | Ragas AnswerCorrectness | Weighted factual F1 (75%) and semantic similarity (25%) against the reference answer |
| Answer Relevancy | Ragas AnswerRelevancy, strictness=3 | Semantic similarity between the original question and questions inferred from the answer |
| Abstention Accuracy | Deterministic | Whether the pipeline's abstention decision matches reference answer availability |

The judge and evaluator embeddings are initialized through the OpenAI-compatible Ollama API. Evaluator dependencies are isolated in the evaluation dependency group.

Metric eligibility is explicit:

| Sample outcome | Faithfulness | Correctness | Relevancy | Abstention Accuracy |
| --- | --- | --- | --- | --- |
| Answerable, answered | Yes | Yes | Yes | Yes |
| Answerable, abstained | No | No | No | Yes |
| Unanswerable, answered | Yes | No | Yes | Yes |
| Unanswerable, abstained | No | No | No | Yes |

All dataset samples are eligible for abstention evaluation, including adversarial and unanswerable questions. Inapplicable generation metrics are recorded as null, not zero. Reports include metric-specific sample counts and overall and category-level summaries. Interpret the semantic means together with answer coverage and abstention accuracy; a high mean over a small subset may hide missed answers.

RAG latency measures retrieval, context construction, generation, validation, and citation resolution, excluding evaluator calls. Generation reports include `evaluation_session_duration_seconds` for the current invocation, including evaluator work and resource lifecycle during evaluation, and counts of restored and newly evaluated samples. Per-sample RAG latencies are persisted across checkpoints and aggregated over all completed samples. Historical session durations are not accumulated; the current session duration is not the total wall-clock time of an interrupted benchmark.

### Running generation evaluation

Install the evaluation dependencies and ensure the same corpus and local services are available:

```bash
uv sync --locked --group evaluation
```

Run a small end-to-end smoke evaluation first:

```bash
uv run --group evaluation python -m scripts.evaluate_generation \
  --dataset evaluation/datasets/aws-reliability/v2/dev.jsonl \
  --k 5 \
  --limit 2 \
  --output data/evaluation/generation-smoke.json
```

Omit `--limit` to evaluate all 70 development samples:

```bash
uv run --group evaluation python -m scripts.evaluate_generation \
  --dataset evaluation/datasets/aws-reliability/v2/dev.jsonl \
  --k 5 \
  --checkpoint data/evaluation/checkpoints/generation-hybrid-k5.json \
  --output data/evaluation/generation-hybrid-k5.json
```

Evaluation runs sequentially and stops on an error. Full runs can take hours on local hardware, so checkpointing is recommended. The final report is saved after successful completion; a checkpoint preserves each successfully scored sample independently.

Two-sample end-to-end smoke runs succeeded with the default 30B judge and with GPT-OSS 20B. The latter also verified interrupted generation evaluation: one result was restored, one was newly evaluated, and the report aggregated both. These runs verify integration, not benchmark quality. No version-controlled generation baseline has been established yet.

### Generation evaluator calibration

Run controlled generation metric checks before a full benchmark:

```bash
uv run --group evaluation python -m scripts.calibrate_generation_metrics \
  --output data/evaluation/calibration-generation-30b.json
```

The calibration suite checks supported, contradicted, and partially supported answers; correct paraphrases, incorrect numerical values, incomplete answers, and a real corpus example; and the relative ordering of relevant and irrelevant answers.

The initial comparison used Ragas 0.4.4, temperature 0.0, provider-default reasoning, a configured 32768-token context window, an 8192-token output limit, and qwen3-embedding:4b:

| Judge | Checks passed | Duration | Observation |
| --- | ---: | ---: | --- |
| qwen3:30b-a3b | 10/10 | 348.74 s | Selected evaluator |
| qwen3:8b | 8/10 | 563.40 s | Two correctness cases exceeded the output limit |
| gemma4:26b-a4b | 9/10 | 264.49 s | One correctness case exceeded the output limit |
| gpt-oss:20b (run 1) | 9/10 | 212.61 s | One correctness score outside the expected range; no execution errors |
| gpt-oss:20b (run 2) | 10/10 | 164.42 s | All checks passed |

The Qwen3 30B judge remains the default. GPT-OSS 20B also passed all five controlled retrieval calibration cases and is a candidate for independent evaluation, pending validation on manually reviewed development samples. Its bulkhead-architecture correctness score varied across repeated runs (0.6846, 0.9346 in an isolated diagnostic, and 0.8275), despite unchanged configured temperature and answer/reference inputs. Temperature zero is not a guarantee of reproducibility. Disabling reasoning in Qwen was faster in a controlled correctness case but produced false-negative classifications; separate end-to-end attempts also encountered token repetition errors. Provider-default reasoning is retained. These limited calibration results do not establish general superiority of one model over another.

### Known limitations

- Faithfulness measures grounding in the entire supplied context, not whether each cited passage supports the answer. Citation correctness and completeness require separate evaluation.
- Answer Correctness depends on reference completeness, statement decomposition, classification, and embedding similarity. Correct additional details may be penalized when absent from the reference.
- Correctness and Relevancy include raw cosine similarity; their theoretical ranges in the current implementation are [-0.25, 1] and [-1, 1], respectively. They are not percentages of correct claims.
- The default generator and judge use the same model family and model tag, so correlated errors and self-evaluation bias are possible. Controlled calibration is necessary but insufficient to establish judge reliability.
- Abstention Accuracy measures the decision against the dataset, not the safety of the response. A combined accuracy may mask different rates of false abstention and answering unanswerable questions.
- Semantic scores are offline evaluation estimates, not runtime verification or security guarantees.

## Resumable evaluation

Both retrieval and generation evaluation support optional JSON checkpoints. Checkpointing is recommended for long-running semantic evaluation. Without a checkpoint, both scripts still report progress and return results as before, but completed samples are not persisted incrementally.

### Start and resume a run

Start a semantic retrieval evaluation using the configured judge:

```bash
uv run --group evaluation python -m scripts.evaluate_retrieval \
  --dataset evaluation/datasets/aws-reliability/v2/dev.jsonl \
  --k 5 \
  --semantic \
  --checkpoint data/evaluation/checkpoints/retrieval-hybrid-k5-semantic.json \
  --output data/evaluation/retrieval-hybrid-k5-semantic.json
```

If interrupted, rerun with the same evaluation settings and add `--resume`:

```bash
uv run --group evaluation python -m scripts.evaluate_retrieval \
  --dataset evaluation/datasets/aws-reliability/v2/dev.jsonl \
  --k 5 \
  --semantic \
  --checkpoint data/evaluation/checkpoints/retrieval-hybrid-k5-semantic.json \
  --output data/evaluation/retrieval-hybrid-k5-semantic.json \
  --resume
```

To resume the full generation evaluation started above:

```bash
uv run --group evaluation python -m scripts.evaluate_generation \
  --dataset evaluation/datasets/aws-reliability/v2/dev.jsonl \
  --k 5 \
  --checkpoint data/evaluation/checkpoints/generation-hybrid-k5.json \
  --output data/evaluation/generation-hybrid-k5.json \
  --resume
```

If the original generation run used `--limit`, retain the same value when resuming. Likewise, retain any environment overrides, such as `EVALUATION_JUDGE_MODEL=gpt-oss:20b` or the historical retrieval baseline's judge output budget of 4096 tokens. Use a different checkpoint for a new experiment.

| CLI state | Behavior |
| --- | --- |
| No checkpoint or resume flag | Evaluate normally, without incremental persistence |
| New checkpoint path | Persist an empty checkpoint before evaluation begins |
| Existing checkpoint without `--resume` | Reject to prevent accidental overwrite |
| `--resume` without a checkpoint or with a missing file | Reject |
| Invalid or incompatible checkpoint | Reject before initializing evaluation services |
| Valid partial checkpoint with `--resume` | Restore completed samples and evaluate pending samples |
| Valid complete checkpoint with `--resume` | Rebuild the final report without initializing retrieval or evaluator services |

### Checkpoint design

The CLI constructs an evaluation run identity and selects the correct typed result model. The shared runner evaluates pending samples sequentially, skips restored samples, and invokes a progress callback with accumulated results in dataset order. The CLI validates and persists the updated checkpoint before reporting progress. Aggregation and final report generation operate over all completed results, including restored ones.

```mermaid
flowchart TD
    CLI[Evaluation CLI] --> Identity[Build run identity]
    Identity --> Checkpoint[Create or load checkpoint]
    Checkpoint --> Validate[Validate run compatibility]
    Validate --> Pending[Evaluate pending samples]
    Pending --> Callback[Progress callback]
    Callback --> Persist[Atomically persist completed results]
    Persist --> Pending
    Validate -->|Already complete| Summary[Aggregate and export report]
    Persist -->|All samples complete| Summary
```

The JSON checkpoint contains a schema version, run identity, and typed per-sample results. The identity records the evaluation type, dataset SHA-256, ordered eligible sample IDs, corpus manifest fingerprint, Ragas version, and relevant retrieval, generation, and evaluator settings. Generation includes all selected samples, while retrieval includes only samples with reference evidence.

Checkpoint writes use a temporary file in the destination directory, flush and synchronize the file, then atomically replace the previous checkpoint. This avoids leaving a partially written JSON checkpoint during normal process interruption. Errors in evaluation or persistence are propagated; the last successful checkpoint remains available. If interrupted during a sample, that sample must be evaluated again, but previously persisted samples are not recomputed.

### Operational constraints

- Use a separate checkpoint per experiment and a separate path for the final report. Keep checkpoints and exploratory reports under ignored `data/evaluation/`; only selected baseline reports belong in version control.
- Use one evaluation process per checkpoint. Concurrent writers and file locking are not supported.
- Resume validates recorded configuration and dataset identity, not the actual bytes of model artifacts or the current Qdrant index. Do not mutate the index, replace models under the same tag, or change evaluation logic during a run.
- Checkpoints store endpoint configuration and result contents. Use trusted local paths and avoid embedding credentials in endpoint URLs. Do not place sensitive result files in version control.
- Checkpoints are per sample, not per metric. Automatic retries and full power-loss durability are not guaranteed.
- Retain completed checkpoints to regenerate reports without re-running model inference. Generation session duration describes the current invocation only.
- Compare semantic benchmarks using the same judge and configuration. A change of judge requires a separate semantic baseline; deterministic retrieval metrics can still be compared when retrieval inputs and settings are unchanged.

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
| `scripts/evaluate_generation.py` | Evaluate generation quality and abstention through the full RAG pipeline. |
| `scripts/calibrate_generation_metrics.py` | Check generation metric behavior against controlled examples and compare evaluator configurations. |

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
├── data/                     # Local, untracked documents, cache, reports, checkpoints
├── evaluation/
│   ├── baselines/            # Version-controlled benchmark results
│   ├── datasets/             # Development and held-out test datasets
│   ├── metrics/              # Retrieval and generation quality metrics
│   ├── aggregation.py        # Overall and category-level summaries
│   ├── checkpoint.py         # Run identity validation and atomic persistence
│   ├── config.py             # Evaluation settings
│   ├── corpus.json           # Versioned corpus definition
│   ├── dataset.py            # Dataset loading and validation
│   ├── embeddings.py         # Evaluator embedding lifecycle
│   ├── llm.py                # Evaluator LLM lifecycle
│   ├── models.py             # Evaluation data models
│   └── runner.py             # Resumable evaluation orchestration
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

- Validate independent evaluator candidates on manually reviewed development samples.
- Establish reproducible semantic retrieval and generation baselines.
- Per-stage observability and evaluation reliability improvements.
- Citation support and completeness evaluation.
- End-to-end quality benchmarks and held-out evaluation.
- Retrieval optimization and reranking.
- Semantic verification, bounded self-correction, and LangGraph orchestration.
- API, user interface, and production security and operational controls.

New retrieval and generation techniques will be introduced and evaluated against the established baseline.

## License

See [LICENSE](LICENSE) for the application source code license. The AWS documents are external source material and retain their own licensing and attribution requirements.
