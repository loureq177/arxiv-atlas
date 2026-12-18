# ArXiv Atlas

Fine-grained topic discovery, trend detection, and semantic search across all
155 official arXiv subjects (Machine Learning by default, plus custom
multi-domain atlases).

## Run

Local with host GPU for both embedding and Ollama topic naming (sequential VRAM
handoff):

```sh
podman compose up -d db ollama       # PostgreSQL 18 + pgvector and GPU-accelerated Ollama
podman exec arxiv-atlas_ollama_1 ollama pull qwen3.5:4b
cp .env.example .env                 # then `set -a; source .env; set +a`
uv sync
source .venv/bin/activate            # exposes `arxiv-atlas` directly (or `uv tool install -e .`)
arxiv-atlas --install-completion     # optional: tab completion for zsh/bash/fish
arxiv-atlas run                      # dashboard at http://127.0.0.1:8000 (manual refresh)
arxiv-atlas refresh                  # manually harvest, embed, and rebuild topics
arxiv-atlas build -d q-bio --since 2024  # optional: build any domain atlas from CLI
```

Or run every service in containers with `podman compose up -d` (docker compose
works too).

`arxiv-atlas run` serves the web dashboard immediately on `127.0.0.1:8000`
without running heavy background refreshes automatically. Trigger a refresh
whenever you want via the **Refresh** button in the dashboard or
`arxiv-atlas refresh` (pass `--auto-refresh` or set `ARXIV_ATLAS_AUTO_REFRESH=1`
to re-enable the daily background loop). Stopping a refresh at any point loses
nothing, and the next run resumes.

## How it works

1. **Harvest.** Metadata comes from arXiv's
   [OAI-PMH endpoint](https://oaipmh.arxiv.org/oai) in the `arXivRaw` format,
   the only one with the date of each version, so `published_at` is the real
   date of the first version. Requests are at least 3 s apart, as arXiv asks.
   Work is split into 30-day windows, each a row in `harvest_runs` holding its
   resumption token, so an interrupted harvest resumes from the last saved page.
2. **Embed.** Each paper's title and abstract become one 1024-dimensional vector
   ([Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B),
   stored as pgvector `halfvec` with an HNSW index). Papers about the same thing
   get nearby vectors, whatever their wording. Only papers without an up-to-date
   vector are embedded, and vectors are reused across domain atlases.
3. **Find topics.** UMAP squeezes the vectors of a 100k sample to 5 dimensions,
   HDBSCAN finds dense groups of papers there, and c-TF-IDF picks the words that
   set each group apart. Every other paper takes the topic of its 10 most
   similar sample papers. Papers in no dense group get no topic rather than a
   wrong one.
4. **Name topics.** After the embedding model releases GPU VRAM, local Ollama
   (`qwen3.5:4b`) runs on the GPU and turns each topic's keywords and recent
   titles into a concise academic title, then unloads immediately. If Ollama is
   unreachable, the dashboard falls back to the topic's top keywords.
5. **Explore.** FastAPI serves the JSON API and a static dark-mode dashboard:
   emerging topics ranked by 3-month vs 12-month share growth (shares rather
   than counts, because arXiv grows every year), topic timelines with recent or
   OpenAlex citation-sorted papers, unified topic and semantic paper search, an
   interactive zoomable 2D map with topic search, and a Domains tab to combine
   any of arXiv's 155 subjects into saved atlases.

See [docs/architecture.md](docs/architecture.md) for the architecture diagram
and evaluation results.

## Evaluation & tests

```sh
uv run python -m arxiv_atlas.evaluation                    # ARI stability, NPMI, trend backtest
uv run pytest                                              # unit tests, no network/DB
TEST_DATABASE_URL=postgresql://.../atlas_test uv run pytest # + database tests
```

The database tests drop the whole schema: use a separate database.
