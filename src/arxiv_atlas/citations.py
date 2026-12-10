"""Fetch and cache arXiv paper citation counts from OpenAlex in bulk.

Every arXiv paper has an official DOI (`10.48550/arXiv.<id>`). OpenAlex resolves up to 50
DOIs per HTTP request and merges preprints with their published journal/conference versions
so citation counts reflect the full impact of the work. Results are cached in `papers` so
sorting a topic by citations hits the network at most once every two weeks.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Sequence
from typing import Any

import httpx
import psycopg

OPENALEX_URL = "https://api.openalex.org/works"
BATCH_SIZE = 50
CACHE_TTL_DAYS = 14

_ARXIV_URL = re.compile(r"arxiv\.org/(?:abs|pdf)/([a-z\-]+/\d+|\d{4}\.\d{4,5})", re.IGNORECASE)
_ARXIV_DOI = re.compile(r"10\.48550/arxiv\.([a-z\-]+/\d+|\d{4}\.\d{4,5})", re.IGNORECASE)

log = logging.getLogger(__name__)


def fetch_citation_counts(
    arxiv_ids: Sequence[str],
    client: httpx.Client | None = None,
) -> dict[str, int]:
    """Return `{arxiv_id: cited_by_count}` for the given papers via OpenAlex."""
    if not arxiv_ids:
        return {}

    wanted = {aid.lower(): aid for aid in arxiv_ids}
    counts: dict[str, int] = {}
    api_key = os.environ.get("OPENALEX_API_KEY")
    contact = os.environ.get("ARXIV_ATLAS_CONTACT")

    owns_client = client is None
    http = client or httpx.Client(timeout=20.0)
    try:
        for start in range(0, len(arxiv_ids), BATCH_SIZE):
            batch = arxiv_ids[start : start + BATCH_SIZE]
            doi_filter = "|".join(f"10.48550/arXiv.{aid}" for aid in batch)
            params: dict[str, str | int] = {
                "filter": f"doi:{doi_filter}",
                "select": "ids,cited_by_count,locations",
                "per-page": BATCH_SIZE,
            }
            if api_key:
                params["api_key"] = api_key
            if contact:
                params["mailto"] = contact

            response = http.get(OPENALEX_URL, params=params)
            response.raise_for_status()
            for work in response.json().get("results", []):
                aid = _extract_arxiv_id(work, wanted)
                if aid is not None:
                    cites = int(work.get("cited_by_count") or 0)
                    counts[aid] = max(counts.get(aid, 0), cites)
    finally:
        if owns_client:
            http.close()

    return counts


def ensure_topic_citations(
    conn: psycopg.Connection,
    run_id: int,
    topic_id: int,
    *,
    max_fetch: int = 500,
    client: httpx.Client | None = None,
) -> int:
    """Populate missing/stale citation counts for papers in one topic; returns updated count.

    Fails gracefully when OpenAlex is unreachable or rate-limited so sorting still works
    with any previously cached counts.
    """
    rows = conn.execute(
        """SELECT p.arxiv_id
           FROM paper_topics pt
           JOIN papers p ON p.arxiv_id = pt.arxiv_id
           WHERE pt.run_id = %s
             AND pt.topic_id = %s
             AND NOT p.is_deleted
             AND (
                 p.citations_updated_at IS NULL
                 OR p.citations_updated_at < now() - (%s * interval '1 day')
             )
           ORDER BY p.published_at ASC
           LIMIT %s""",
        (run_id, topic_id, CACHE_TTL_DAYS, max_fetch),
    ).fetchall()
    if not rows:
        return 0

    stale_ids = [str(r[0]) for r in rows]
    try:
        fetched = fetch_citation_counts(stale_ids, client=client)
    except httpx.HTTPError as exc:
        log.warning("OpenAlex citation lookup failed (%s); using cached counts", exc)
        return 0

    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            """UPDATE papers
               SET citation_count = %s, citations_updated_at = now()
               WHERE arxiv_id = %s""",
            [(fetched.get(aid, 0), aid) for aid in stale_ids],
        )
    return len(stale_ids)


def _extract_arxiv_id(work: dict[str, Any], wanted: dict[str, str]) -> str | None:
    """Match an OpenAlex work back to one of our requested arXiv IDs."""
    ids = work.get("ids") or {}
    doi = str(ids.get("doi") or "")
    if match := _ARXIV_DOI.search(doi):
        key = match.group(1).lower()
        if key in wanted:
            return wanted[key]

    for loc in work.get("locations") or []:
        url = str(loc.get("landing_page_url") or "")
        if match := _ARXIV_URL.search(url):
            key = match.group(1).lower()
            if key in wanted:
                return wanted[key]
    return None
