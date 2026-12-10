# ArXiv Atlas — Architecture

```mermaid
flowchart LR
    ArXiv["arXiv OAI-PMH"] --> Harvester
    Harvester --> Postgres["PostgreSQL"]
    Postgres --> Embedder["Qwen3-Embedding-0.6B"]
    Embedder --> PgVector["pgvector"]
    PgVector --> Topics["UMAP + HDBSCAN + c-TF-IDF"]
    Topics --> Postgres
    Postgres --> Ollama["Ollama (qwen3.5:4b)"]
    Ollama --> Postgres
    OpenAlex["OpenAlex API"] --> API["FastAPI"]
    Postgres --> API
    PgVector --> API
    Embedder --> API
    API --> Web["Web Dashboard"]
```

## Stack & Models

| Component | Technology | Role |
|---|---|---|
| **Ingestion** | arXiv OAI-PMH (`arXivRaw`) | Fetches papers for any combination of arXiv's 155 subjects in resumable 30-day windows, keeping the real first-version publication date (`published_at`). |
| **Relational store** | PostgreSQL 18 | Stores paper metadata, harvest checkpoints, multiple saved domain atlases, discovered topics, 2D map coordinates, and cached citation counts. |
| **Vector store** | pgvector (`halfvec` + HNSW) | Stores 1024-dimensional paper embeddings in half precision and serves approximate nearest-neighbour semantic search in ~65 ms. |
| **Embeddings** | Qwen3-Embedding-0.6B (GPU) | Converts each paper's title and abstract (and user search queries) into normalized semantic vectors; existing vectors are reused across domain atlases. |
| **Topic discovery** | UMAP + HDBSCAN + c-TF-IDF | Projects a 100k sample to 5D for density-based clustering (leaving noise unassigned) and 2D for the map, extracts distinctive keywords, and assigns all remaining papers by 10-nearest-neighbour vote. |
| **Topic naming** | Ollama (`qwen3.5:4b`, GPU CDI) | Generates concise academic titles from keywords and recent paper titles after the embedding model releases VRAM, then unloads immediately. |
| **Citations** | OpenAlex API | Resolves official arXiv DOIs in batches of 50 when sorting a topic by citations and caches the counts in PostgreSQL for 14 days. |
| **Server & UI** | FastAPI + ES Modules / Canvas | A single local process (`127.0.0.1:8000`) runs daily refreshes, background domain builds, and serves a zero-build dark dashboard (SVG charts + HTML5 canvas map). |

## Evaluation (Machine Learning atlas — 429,395 papers, 448 topics)

| Metric | Result | Meaning |
|---|---|---|
| **Keyword coherence (NPMI)** | **0.319** mean / **0.327** median | Top keywords co-occur in abstracts far more often than chance (typical LDA/BERTopic: 0.05–0.18). |
| **Seed stability (ARI)** | **0.893** (assigned) / 0.523 (all) | Independent random seeds discover nearly identical clusters on core papers. |
| **Trend backtest (RLVR/GRPO)** | **Top 10 in 2025-02** → **#1 (8.5×)** in 2025-05 | Caught the DeepSeek-R1 reasoning wave immediately using only past data (zero future leakage). |
| **Trend backtest (Mamba / LoRA)** | **Top 10 in 2024-03** (3.0×) / **#1 in 2022-05** (3.0×) | Reliably surfaced earlier major ML waves when they began accelerating. |
| **Full 100k refit** | **12 min**, **4.1 GB** peak RAM | Atomic single-transaction replacement of 429k assignments on a 14 GB laptop. |
