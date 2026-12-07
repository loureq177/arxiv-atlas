"""One pass of the whole pipeline. Everything the atlas shows is produced here."""

from __future__ import annotations

import logging
from datetime import date

import psycopg

from arxiv_atlas.db.migrate import migrate
from arxiv_atlas.embeddings.model import Embedder
from arxiv_atlas.embeddings.pipeline import embed_pending
from arxiv_atlas.embeddings.store import EmbeddingStore
from arxiv_atlas.ingestion.harvest import Harvester
from arxiv_atlas.ingestion.oai_client import OaiClient
from arxiv_atlas.ingestion.repository import Repository
from arxiv_atlas.topics.fit import FitParams
from arxiv_atlas.topics.pipeline import refit
from arxiv_atlas.topics.store import TopicStore

log = logging.getLogger(__name__)

# Topics and trends start here; older papers are in the database only because arXiv
# changed their metadata later.
TOPICS_SINCE = date(2020, 1, 1)
# Papers the topics are fitted on, bounded by RAM; the rest join their nearest ones.
SAMPLE_SIZE = 100_000


def refresh(conn: psycopg.Connection, client: OaiClient, embedder: Embedder) -> None:
    """Bring the atlas up to date: new papers, their vectors, and topics found anew.

    The first pass downloads and embeds the whole history, later ones only what changed.
    Every step resumes where an interrupted pass stopped.
    """
    migrate(conn)
    Harvester(client, Repository(conn)).sync()
    embed_pending(EmbeddingStore(conn), embedder)
    run_id = refit(TopicStore(conn), embedder.name, TOPICS_SINCE, SAMPLE_SIZE, FitParams())
    log.info("refresh done: topic run %d", run_id)
