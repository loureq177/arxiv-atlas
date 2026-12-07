"""Command-line entry point: `arxiv-atlas <command>`."""

import logging
import os
import time
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from datetime import UTC, datetime

import psycopg
import typer

from arxiv_atlas.embeddings.store import EmbeddingStore
from arxiv_atlas.ingestion.oai_client import OaiClient
from arxiv_atlas.topics.store import TopicRun, TopicStore

DEFAULT_DSN = "postgresql://atlas:atlas@localhost:5432/atlas"
REFRESH_EVERY = 24 * 3600  # seconds; arXiv announces new papers once a day

log = logging.getLogger("arxiv_atlas")
app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback()
def main() -> None:
    """Topics and trends in arXiv machine-learning papers."""
    # Libraries only report problems; our own modules also report progress.
    logging.basicConfig(
        level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    log.setLevel(logging.INFO)


@app.command()
def run() -> None:
    """Keep the atlas up to date: refresh now, then once a day."""
    from arxiv_atlas.embeddings.model import SentenceTransformerEmbedder
    from arxiv_atlas.refresh import refresh

    embedder = SentenceTransformerEmbedder()
    while True:
        started = time.monotonic()
        try:
            with _db() as conn, OaiClient(contact=os.environ.get("ARXIV_ATLAS_CONTACT")) as client:
                refresh(conn, client, embedder)
        except Exception:
            # Nothing is lost: the next pass resumes where this one stopped.
            log.exception("refresh failed; trying again at the next one")
        time.sleep(max(0.0, started + REFRESH_EVERY - time.monotonic()))


# The commands below show results in the terminal until the dashboard does.


@app.command()
def search(query: str) -> None:
    """Find papers by meaning, not keywords."""
    from arxiv_atlas.embeddings.model import SentenceTransformerEmbedder

    embedder = SentenceTransformerEmbedder()
    with _db() as conn:
        hits = EmbeddingStore(conn).search(embedder.name, embedder.embed_query(query), k=10)
    for hit in hits:
        print(
            f"{hit.similarity:.3f}  {_day(hit.published_at)}  {hit.arxiv_id:<12} "
            f"{hit.primary_category:<8} {hit.title}"
        )


@app.command()
def topics() -> None:
    """List the largest topics with their keywords."""
    with _db() as conn:
        store = TopicStore(conn)
        summary = store.summary(_latest_run(store).id)
    total = sum(t.papers for t in summary)
    unassigned = sum(t.papers for t in summary if t.topic_id is None)
    found = [t for t in summary if t.topic_id is not None]
    print(
        f"{len(found)} topics over {total} papers, {unassigned / max(total, 1):.0%} fit none"
        f"\n\n{'topic':>5}  {'papers':>6}  keywords"
    )
    for topic in found[:30]:
        print(f"{topic.topic_id:>5}  {topic.papers:>6}  {', '.join(topic.keywords[:8])}")


@app.command()
def trends() -> None:
    """Topics whose share of new papers grows fastest: the emerging ones."""
    from arxiv_atlas.trends.growth import rank_by_growth
    from arxiv_atlas.trends.store import monthly_counts

    with _db() as conn:
        store = TopicStore(conn)
        run = _latest_run(store)
        counts = monthly_counts(conn, run.id)
        keywords = {t.topic_id: t.keywords for t in store.summary(run.id)}
    try:
        ranked = rank_by_growth(counts)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    row = {topic: i for i, topic in enumerate(counts.topic_ids)}
    shares = counts.shares()[:, -24:]
    print(
        "share of papers in the last 3 months vs the 12 before, "
        f"up to {counts.months[-1]:%Y-%m}\n\n"
        f"{'topic':>5}  {'papers':>6}  {'share':>6}  {'before':>6}  {'growth':>6}  "
        f"{'last 24 months':<24}  keywords"
    )
    for t in ranked[:20]:
        print(
            f"{t.topic_id:>5}  {t.papers:>6}  {t.share:>6.2%}  {t.share_before:>6.2%}  "
            f"{t.growth:>5.1f}x  {_sparkline(shares[row[t.topic_id]]):<24}  "
            f"{', '.join(keywords[t.topic_id][:5])}"
        )


@contextmanager
def _db() -> Generator[psycopg.Connection]:
    with psycopg.connect(os.environ.get("DATABASE_URL", DEFAULT_DSN), autocommit=True) as conn:
        yield conn


def _latest_run(store: TopicStore) -> TopicRun:
    run = store.run()
    if run is None:
        raise SystemExit("no topics yet: `arxiv-atlas run` finds them")
    return run


def _sparkline(values: Iterable[float]) -> str:
    values = list(values)
    top = max(values, default=0) or 1
    return "".join(" ▁▂▃▄▅▆▇█"[round(8 * v / top)] for v in values)


def _day(value: datetime | None) -> str:
    return value.astimezone(UTC).date().isoformat() if value else "-"
