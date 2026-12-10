"""One pass of the whole pipeline for a chosen set of arXiv domains."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import date

import psycopg

from arxiv_atlas.db.migrate import migrate
from arxiv_atlas.domains import DEFAULT_DOMAIN_KEYS, resolve_domains
from arxiv_atlas.embeddings.model import Embedder
from arxiv_atlas.embeddings.pipeline import embed_pending
from arxiv_atlas.embeddings.store import EmbeddingStore
from arxiv_atlas.ingestion.harvest import Harvester
from arxiv_atlas.ingestion.oai_client import OaiClient
from arxiv_atlas.ingestion.repository import Repository
from arxiv_atlas.labeling import TopicNamer, label_run
from arxiv_atlas.topics.fit import FitParams
from arxiv_atlas.topics.pipeline import refit
from arxiv_atlas.topics.store import TopicStore

log = logging.getLogger(__name__)

# Topics and trends start here by default; older papers are in the database only because
# arXiv changed their metadata later.
TOPICS_SINCE = date(2020, 1, 1)
# Papers the topics are fitted on, bounded by RAM; the rest join their nearest ones.
SAMPLE_SIZE = 100_000

type ProgressCallback = Callable[[str, str, int, int], None]


def refresh(
    conn: psycopg.Connection,
    client: OaiClient,
    embedder: Embedder,
    namer: TopicNamer | None = None,
    *,
    domain_keys: Sequence[str] = DEFAULT_DOMAIN_KEYS,
    since: date = TOPICS_SINCE,
    sample_size: int = SAMPLE_SIZE,
    on_progress: ProgressCallback | None = None,
) -> int:
    """Bring an atlas for `domain_keys` up to date and return its new topic run id.

    The first pass downloads and embeds the domain history, later ones only what changed.
    Every step resumes where an interrupted pass stopped.
    """
    keys, oai_sets, categories, name = resolve_domains(domain_keys)

    def report(stage: str, detail: str, done: int = 0, total: int = 0) -> None:
        if on_progress is not None:
            on_progress(stage, detail, done, total)

    migrate(conn)

    report("harvest", f"Syncing {', '.join(oai_sets)}", 0, 1)
    Harvester(client, Repository(conn), sets=oai_sets, categories=categories).sync(
        since=since,
        on_progress=lambda detail, done, total: report("harvest", detail, done, total),
    )

    report("embed", "Preparing embeddings", 0, 1)
    embed_pending(
        EmbeddingStore(conn),
        embedder,
        categories=categories,
        since=since,
        on_progress=lambda done, total: report(
            "embed", f"{done:,} / {total:,} papers embedded", done, total
        ),
    )

    report("topics", "Discovering topics (UMAP + HDBSCAN)", 0, 1)
    run_id = refit(
        TopicStore(conn),
        embedder.name,
        since,
        sample_size,
        FitParams(),
        name=name,
        domain_keys=keys,
        categories=categories,
        on_progress=lambda detail: report("topics", detail, 0, 0),
    )

    if namer is not None:
        # Free the embedding model's VRAM so Ollama gets the full GPU during topic naming.
        unload_embedder = getattr(embedder, "unload", None)
        if callable(unload_embedder):
            unload_embedder()
        report("label", "Naming topics on GPU", 0, 1)
        label_run(
            conn,
            run_id,
            namer,
            on_progress=lambda done, total: report(
                "label", f"{done} / {total} topics named", done, total
            ),
        )
        # Immediately release Ollama's VRAM once labeling finishes so search gets the GPU back.
        unload_namer = getattr(namer, "unload", None)
        if callable(unload_namer):
            unload_namer()

    report("done", f"Ready ({name})", 1, 1)
    log.info("refresh done: %s (topic run %d)", name, run_id)
    return run_id
