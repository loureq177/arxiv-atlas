# ArXiv Atlas

Fine-grained topic discovery and trend detection for arXiv ML papers
(cs.LG, cs.CL, cs.AI, stat.ML).

## Run

```sh
podman compose up -d                 # PostgreSQL 18 + pgvector (docker compose works too)
cp .env.example .env                 # then `set -a; source .env; set +a`
uv sync
uv run arxiv-atlas run
```

`run` keeps the atlas up to date: it refreshes now and then once a day. The first
refresh downloads and embeds the whole history, which takes hours; later ones take
minutes. Stopping it at any point loses nothing, the next start resumes.

Until the dashboard exists, results are shown in the terminal:

```sh
uv run arxiv-atlas trends                            # emerging topics
uv run arxiv-atlas topics                            # largest topics
uv run arxiv-atlas search "LLM agents that use tools"
```

## How a refresh works

1. **Harvest.** Metadata comes from arXiv's [OAI-PMH endpoint](https://oaipmh.arxiv.org/oai)
   in the `arXivRaw` format, the only one with the date of each version, so
   `published_at` is the real date of the first version. Requests are at least 3 s
   apart, as arXiv asks. Work is split into 30-day windows, each a row in
   `harvest_runs` holding its resumption token, so an interrupted harvest resumes from
   the last saved page.
2. **Embed.** Each paper's title and abstract become one 1024-dimensional vector
   ([Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), stored
   as pgvector `halfvec` with an HNSW index). Papers about the same thing get nearby
   vectors, whatever their wording. Only papers without an up-to-date vector are
   embedded, so a changed abstract is embedded again.
3. **Find topics.** UMAP squeezes the vectors of a 100k sample to 5 dimensions, HDBSCAN
   finds dense groups of papers there, and c-TF-IDF picks the words that set each
   group apart. Every other paper takes the topic of its 10 most similar sample papers.
   Papers in no dense group get no topic rather than a wrong one. Topics are found
   anew on every refresh, because that is the only way a new topic can appear.
4. **Trends** are computed when shown: a topic's growth is its share of all papers in
   the last 3 months divided by its share in the 12 months before. Shares, not counts,
   because arXiv itself grows every year.

## Tests

```sh
uv run pytest                                              # unit tests, no network/DB
TEST_DATABASE_URL=postgresql://.../atlas_test uv run pytest # + database tests
```

The database tests drop the whole schema: use a separate database.
