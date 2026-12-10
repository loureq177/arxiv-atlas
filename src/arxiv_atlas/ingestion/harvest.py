"""Harvest orchestration: split work into datestamp windows, resume after crashes.

OAI-PMH filters by *datestamp* (last metadata change), not by submission date. Every
record has exactly one current datestamp, so covering all windows from arXiv's
earliest datestamp to today yields every record; a record modified mid-harvest moves
to a recent window and is picked up there or by the next sync.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime, timedelta
from typing import Protocol

from arxiv_atlas.ingestion.oai_client import OaiClient
from arxiv_atlas.ingestion.parser import OaiError, OaiPage, Paper
from arxiv_atlas.ingestion.repository import HarvestRun

log = logging.getLogger(__name__)

# arXiv exposes per-subject sets, so we never download all of cs.
TARGET_SETS: dict[str, str] = {
    "cs:cs:LG": "cs.LG",
    "cs:cs:CL": "cs.CL",
    "cs:cs:AI": "cs.AI",
    "stat:stat:ML": "stat.ML",
}
TARGET_CATEGORIES = frozenset(TARGET_SETS.values())
EARLIEST_DATESTAMP = date(2005, 9, 16)  # from the endpoint's Identify response
# Small enough that a window which has to restart loses little, large enough to keep
# the number of runs low.
WINDOW_DAYS = 30


class HarvestRepository(Protocol):
    def find_unfinished_run(
        self, set_spec: str, from_date: date, until_date: date
    ) -> HarvestRun | None: ...
    def start_run(self, set_spec: str, from_date: date, until_date: date) -> int: ...
    def restart_run(self, run_id: int) -> None: ...
    def save_page(self, run_id: int, page: OaiPage, papers: list[Paper]) -> None: ...
    def finish_run(self, run_id: int) -> None: ...
    def fail_run(self, run_id: int, error: str) -> None: ...
    def last_done_until(self, set_spec: str) -> date | None: ...


def date_windows(start: date, end: date, days: int) -> list[tuple[date, date]]:
    """Consecutive, non-overlapping, inclusive windows covering [start, end]."""
    if days < 1:
        raise ValueError("window must be at least one day")
    windows = []
    cursor = start
    while cursor <= end:
        window_end = min(cursor + timedelta(days=days - 1), end)
        windows.append((cursor, window_end))
        cursor = window_end + timedelta(days=1)
    return windows


def is_relevant(paper: Paper, categories: Iterable[str] = TARGET_CATEGORIES) -> bool:
    return not set(paper.categories).isdisjoint(categories)


class Harvester:
    def __init__(
        self,
        client: OaiClient,
        repo: HarvestRepository,
        sets: Iterable[str] = TARGET_SETS,
        categories: Iterable[str] = TARGET_CATEGORIES,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._client = client
        self._repo = repo
        self._sets = list(sets)
        self._categories = frozenset(categories)
        self._now = now

    def sync(
        self,
        on_progress: Callable[[str, int, int], None] | None = None,
        since: date | None = None,
    ) -> None:
        """Fetch everything not harvested yet: the whole history at first, then changes.

        Each set continues from the last day it completed. That day is fetched again
        because records stamped with it may have arrived after that run finished;
        upserts make the overlap harmless. An interrupted sync resumes the same window.
        """
        today = self._now().date()
        plan: list[tuple[str, date, date]] = []
        for set_spec in self._sets:
            default_start = since or EARLIEST_DATESTAMP
            start = self._repo.last_done_until(set_spec) or default_start
            for from_date, until_date in date_windows(start, today, WINDOW_DAYS):
                plan.append((set_spec, from_date, until_date))
        total = len(plan)
        for idx, (set_spec, from_date, until_date) in enumerate(plan):
            if on_progress is not None:
                on_progress(f"{set_spec} ({from_date}..{until_date})", idx, total)
            self.harvest_window(set_spec, from_date, until_date)
        if on_progress is not None:
            on_progress("harvest complete", total, total)

    def harvest_window(self, set_spec: str, from_date: date, until_date: date) -> None:
        run = self._repo.find_unfinished_run(set_spec, from_date, until_date)
        if run is None:
            run_id = self._repo.start_run(set_spec, from_date, until_date)
            token = None
        else:
            run_id = run.id
            token = run.resumption_token if self._token_usable(run) else None
            if token is None:
                self._repo.restart_run(run_id)

        log.info(
            "%s %s..%s: %s",
            set_spec,
            from_date,
            until_date,
            "resuming" if token else "starting",
        )
        try:
            page = self._fetch(set_spec, from_date, until_date, token, run_id)
            while True:
                relevant = [p for p in page.papers if is_relevant(p, self._categories)]
                self._repo.save_page(run_id, page, relevant)
                log.info(
                    "%s %s..%s: page with %d records, %d kept",
                    set_spec,
                    from_date,
                    until_date,
                    page.records_seen,
                    len(relevant),
                )
                if page.resumption_token is None:
                    break
                page = self._fetch(set_spec, from_date, until_date, page.resumption_token, run_id)
        except BaseException as exc:
            self._repo.fail_run(run_id, repr(exc))
            raise
        self._repo.finish_run(run_id)

    def _fetch(
        self, set_spec: str, from_date: date, until_date: date, token: str | None, run_id: int
    ) -> OaiPage:
        if token is None:
            return self._client.list_records(set_spec, from_date, until_date)
        try:
            return self._client.resume(token)
        except OaiError as exc:
            if exc.code != "badResumptionToken":
                raise
            # Tokens expire; the window restarts from scratch and upserts dedupe it.
            log.warning("resumption token rejected, restarting window: %s", exc)
            self._repo.restart_run(run_id)
            return self._client.list_records(set_spec, from_date, until_date)

    def _token_usable(self, run: HarvestRun) -> bool:
        if run.resumption_token is None:
            return False
        return run.token_expires_at is None or run.token_expires_at > self._now()
