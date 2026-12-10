"""Background build manager for multi-domain atlases with live stage progress."""

from __future__ import annotations

import logging
import os
import threading
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Literal

import psycopg

from arxiv_atlas.domains import resolve_domains
from arxiv_atlas.embeddings.model import Embedder
from arxiv_atlas.ingestion.oai_client import OaiClient
from arxiv_atlas.labeling import OllamaNamer
from arxiv_atlas.refresh import refresh

log = logging.getLogger(__name__)

# Relative weight of each pipeline stage for the overall progress bar.
_STAGE_RANGE: dict[str, tuple[float, float]] = {
    "harvest": (0.0, 0.25),
    "embed": (0.25, 0.55),
    "topics": (0.55, 0.80),
    "label": (0.80, 0.99),
    "done": (1.0, 1.0),
}


@dataclass
class BuildJob:
    id: str
    name: str
    domain_keys: list[str]
    since: str
    status: Literal["running", "done", "failed"] = "running"
    stage: str = "harvest"
    detail: str = "Starting…"
    done: int = 0
    total: int = 0
    progress: float = 0.0
    run_id: int | None = None
    error: str | None = None
    started_at: str = ""
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "domain_keys": self.domain_keys,
            "since": self.since,
            "status": self.status,
            "stage": self.stage,
            "detail": self.detail,
            "done": self.done,
            "total": self.total,
            "progress": round(self.progress, 4),
            "run_id": self.run_id,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class BuildManager:
    """Runs at most one domain atlas build at a time so RAM and VRAM stay bounded."""

    def __init__(
        self,
        dsn: str | None,
        get_embedder: Callable[[], Embedder],
    ) -> None:
        self._dsn = dsn
        self._get_embedder = get_embedder
        self._lock = threading.Lock()
        self._jobs: list[BuildJob] = []

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [job.to_dict() for job in reversed(self._jobs[-10:])]

    def has_running(self) -> bool:
        with self._lock:
            return any(j.status == "running" for j in self._jobs)

    def start(self, domain_keys: Sequence[str], since: date) -> BuildJob:
        if self._dsn is None:
            raise RuntimeError("background builds require a database DSN")
        keys, _, _, name = resolve_domains(domain_keys)
        with self._lock:
            if any(j.status == "running" for j in self._jobs):
                raise RuntimeError("a build is already in progress")
            job = BuildJob(
                id=uuid.uuid4().hex[:10],
                name=name,
                domain_keys=keys,
                since=since.isoformat(),
                started_at=datetime.now(UTC).isoformat(),
            )
            self._jobs.append(job)

        thread = threading.Thread(
            target=self._run,
            args=(job, keys, since),
            name=f"atlas-build-{job.id}",
            daemon=True,
        )
        thread.start()
        return job

    def _run(self, job: BuildJob, keys: list[str], since: date) -> None:
        assert self._dsn is not None

        def on_progress(stage: str, detail: str, done: int, total: int) -> None:
            lo, hi = _STAGE_RANGE.get(stage, (0.0, 1.0))
            frac = (done / total) if total > 0 else 0.5
            frac = max(0.0, min(1.0, frac))
            with self._lock:
                job.stage = stage
                job.detail = detail
                job.done = done
                job.total = total
                job.progress = lo + (hi - lo) * frac

        try:
            embedder = self._get_embedder()
            with (
                psycopg.connect(self._dsn, autocommit=True) as conn,
                OaiClient(contact=os.environ.get("ARXIV_ATLAS_CONTACT")) as client,
                OllamaNamer() as namer,
            ):
                run_id = refresh(
                    conn,
                    client,
                    embedder,
                    namer=namer,
                    domain_keys=keys,
                    since=since,
                    on_progress=on_progress,
                )
            with self._lock:
                job.status = "done"
                job.stage = "done"
                job.progress = 1.0
                job.run_id = run_id
                job.finished_at = datetime.now(UTC).isoformat()
        except Exception as exc:
            log.exception("domain build %s (%s) failed", job.id, job.name)
            with self._lock:
                job.status = "failed"
                job.stage = "failed"
                job.error = str(exc)
                job.detail = f"Failed: {exc}"
                job.finished_at = datetime.now(UTC).isoformat()
