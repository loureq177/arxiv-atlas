"""Embed every paper that has no up-to-date vector. Safe to interrupt and rerun."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from datetime import date

from arxiv_atlas.embeddings.model import Embedder
from arxiv_atlas.embeddings.store import EmbeddingStore

log = logging.getLogger(__name__)


def embed_pending(
    store: EmbeddingStore,
    embedder: Embedder,
    chunk_size: int = 1024,
    *,
    categories: Sequence[str] | None = None,
    since: date | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> int:
    """Embed in chunks, each committed on its own, and return how many were embedded.

    An interrupted run loses at most the chunk in progress; the next run finds the rest
    still pending.
    """
    total = store.count_pending(embedder.name, categories=categories, since=since)
    log.info("%d papers to embed with %s", total, embedder.name)
    if on_progress is not None:
        on_progress(0, total)
    done, after, started = 0, "", time.monotonic()
    while batch := store.pending(
        embedder.name, after, chunk_size, categories=categories, since=since
    ):
        store.save(embedder.name, batch, embedder.embed_documents([p.text for p in batch]))
        done += len(batch)
        after = batch[-1].arxiv_id
        rate = done / (time.monotonic() - started)
        if on_progress is not None:
            on_progress(done, total)
        log.info(
            "%d/%d embedded, %.0f papers/s, %.0f min left",
            done,
            total,
            rate,
            max(total - done, 0) / rate / 60,
        )
    return done
