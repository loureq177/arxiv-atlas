"""Command-line entry point: `arxiv-atlas run`, `refresh`, and `build`."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated
from urllib.parse import urlparse

import psycopg
import typer

from arxiv_atlas.domains import DEFAULT_DOMAIN_KEYS, DOMAINS
from arxiv_atlas.embeddings.model import Embedder, Vectors

DEFAULT_DSN = "postgresql://atlas:atlas@localhost:5432/atlas"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
REFRESH_EVERY = 24 * 3600  # seconds; arXiv announces new papers once a day
DB_START_TIMEOUT_SEC = 20.0
_LOCAL_HOSTS = frozenset({"", "localhost", "127.0.0.1", "::1"})

log = logging.getLogger("arxiv_atlas")
app = typer.Typer(no_args_is_help=True, add_completion=True)


def _db_reachable(dsn: str) -> bool:
    try:
        with psycopg.connect(dsn, connect_timeout=2):
            return True
    except psycopg.OperationalError:
        return False


def _find_compose_file() -> Path | None:
    for root in (Path.cwd(), Path(__file__).resolve().parents[2]):
        candidate = root / "compose.yaml"
        if candidate.is_file():
            return candidate
    return None


def _ensure_postgres(dsn: str) -> None:
    """Start the local compose `db` service automatically when PostgreSQL is not running."""
    if _db_reachable(dsn):
        return
    host = (urlparse(dsn).hostname or "").lower()
    if host not in _LOCAL_HOSTS:
        typer.echo(f"PostgreSQL at {host} is unreachable.", err=True)
        raise typer.Exit(1)

    compose_file = _find_compose_file()
    engine = shutil.which("podman") or shutil.which("docker")
    if compose_file is None or engine is None:
        typer.echo(
            "PostgreSQL is not running and no local compose.yaml / podman|docker was found.",
            err=True,
        )
        raise typer.Exit(1)

    log.info("PostgreSQL is not running; starting db service via %s compose", Path(engine).name)
    try:
        subprocess.run(
            [engine, "compose", "-f", str(compose_file), "up", "-d", "db"],
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        typer.echo(f"Failed to start PostgreSQL via compose (exit {exc.returncode}).", err=True)
        raise typer.Exit(1) from exc

    deadline = time.monotonic() + DB_START_TIMEOUT_SEC
    while time.monotonic() < deadline:
        if _db_reachable(dsn):
            return
        time.sleep(0.5)
    typer.echo("PostgreSQL container started but did not accept connections in time.", err=True)
    raise typer.Exit(1)


def _complete_domain(incomplete: str) -> list[tuple[str, str]]:
    needle = incomplete.lower()
    return [
        (d.key, d.label) for d in DOMAINS if needle in d.key.lower() or needle in d.label.lower()
    ][:40]


class _LockedEmbedder:
    """Serializes calls into the shared SentenceTransformer across search and refresh."""

    def __init__(self, inner: Embedder, lock: threading.Lock) -> None:
        self._inner = inner
        self._lock = lock
        self.name = inner.name

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        with self._lock:
            return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> Vectors:
        with self._lock:
            return self._inner.embed_query(text)

    def unload(self) -> None:
        with self._lock:
            unload_fn = getattr(self._inner, "unload", None)
            if callable(unload_fn):
                unload_fn()


@app.callback()
def main() -> None:
    """Topics, trends and semantic search across arXiv."""
    # Libraries only report problems; our own modules also report progress.
    logging.basicConfig(
        level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    log.setLevel(logging.INFO)


@app.command()
def run(
    auto_refresh: Annotated[
        bool,
        typer.Option(
            "--auto-refresh/--no-auto-refresh",
            envvar="ARXIV_ATLAS_AUTO_REFRESH",
            help="Run the daily background refresh loop automatically (disabled by default).",
        ),
    ] = False,
) -> None:
    """Serve the web dashboard (use `refresh` or the UI button to update, or --auto-refresh)."""
    import uvicorn

    from arxiv_atlas.api.app import create_app
    from arxiv_atlas.api.jobs import BuildManager

    dsn = os.environ.get("DATABASE_URL", DEFAULT_DSN)
    _ensure_postgres(dsn)
    host = os.environ.get("HOST", DEFAULT_HOST)
    port = int(os.environ.get("PORT", str(DEFAULT_PORT)))

    embed_lock = threading.Lock()
    embedder_holder: list[Embedder] = []

    def get_embedder() -> Embedder:
        with embed_lock:
            if not embedder_holder:
                from arxiv_atlas.embeddings.model import SentenceTransformerEmbedder

                embedder_holder.append(_LockedEmbedder(SentenceTransformerEmbedder(), embed_lock))
            return embedder_holder[0]

    manager = BuildManager(dsn, get_embedder)
    stop_event = threading.Event()
    if auto_refresh:
        worker = threading.Thread(
            target=_refresh_loop,
            args=(dsn, get_embedder, manager, stop_event),
            name="atlas-refresh",
            daemon=True,
        )
        worker.start()

    api = create_app(dsn=dsn, get_embedder=get_embedder, build_manager=manager)
    log.info(
        "serving dashboard at http://%s:%d (auto-refresh %s)",
        host,
        port,
        "enabled" if auto_refresh else "off",
    )
    try:
        uvicorn.run(api, host=host, port=port, log_level="warning")
    finally:
        stop_event.set()


@app.command(name="refresh")
def refresh_cmd(
    domain: Annotated[
        list[str] | None,
        typer.Option(
            "--domain",
            "-d",
            help="Domain(s) to refresh (defaults to the default ML atlas).",
            autocompletion=_complete_domain,
        ),
    ] = None,
    since: Annotated[
        int,
        typer.Option("--since", help="Include papers published from Jan 1 of this year."),
    ] = 2020,
) -> None:
    """Run one manual refresh pass (harvest, embed, refit topics, name topics)."""
    from arxiv_atlas.embeddings.model import SentenceTransformerEmbedder
    from arxiv_atlas.ingestion.oai_client import OaiClient
    from arxiv_atlas.labeling import OllamaNamer
    from arxiv_atlas.refresh import refresh

    dsn = os.environ.get("DATABASE_URL", DEFAULT_DSN)
    _ensure_postgres(dsn)
    keys = domain if domain else list(DEFAULT_DOMAIN_KEYS)
    embedder = SentenceTransformerEmbedder()
    with (
        psycopg.connect(dsn, autocommit=True) as conn,
        OaiClient(contact=os.environ.get("ARXIV_ATLAS_CONTACT")) as client,
        OllamaNamer() as namer,
    ):
        run_id = refresh(
            conn,
            client,
            embedder,
            namer=namer,
            domain_keys=keys,
            since=date(since, 1, 1),
        )
    log.info("saved atlas run %d", run_id)


@app.command()
def build(
    domain: Annotated[
        list[str],
        typer.Option(
            "--domain",
            "-d",
            help="Domain or arXiv subject code (repeat to combine, e.g. -d ml -d q-bio.NC).",
            autocompletion=_complete_domain,
        ),
    ],
    since: Annotated[
        int,
        typer.Option("--since", help="Include papers published from Jan 1 of this year."),
    ] = 2020,
) -> None:
    """Build and save an atlas for one or more arXiv domains."""
    from arxiv_atlas.embeddings.model import SentenceTransformerEmbedder
    from arxiv_atlas.ingestion.oai_client import OaiClient
    from arxiv_atlas.labeling import OllamaNamer
    from arxiv_atlas.refresh import refresh

    dsn = os.environ.get("DATABASE_URL", DEFAULT_DSN)
    _ensure_postgres(dsn)
    embedder = SentenceTransformerEmbedder()
    with (
        psycopg.connect(dsn, autocommit=True) as conn,
        OaiClient(contact=os.environ.get("ARXIV_ATLAS_CONTACT")) as client,
        OllamaNamer() as namer,
    ):
        run_id = refresh(
            conn,
            client,
            embedder,
            namer=namer,
            domain_keys=domain,
            since=date(since, 1, 1),
        )
    log.info("saved atlas run %d", run_id)


def _refresh_loop(
    dsn: str,
    get_embedder: Callable[[], Embedder],
    manager: object,
    stop_event: threading.Event,
) -> None:
    from arxiv_atlas.api.jobs import BuildManager
    from arxiv_atlas.db.migrate import migrate
    from arxiv_atlas.ingestion.oai_client import OaiClient
    from arxiv_atlas.labeling import OllamaNamer, label_run
    from arxiv_atlas.refresh import refresh

    assert isinstance(manager, BuildManager)

    while not stop_event.is_set():
        if manager.has_running():
            stop_event.wait(30)
            continue
        delay = 0.0
        try:
            with psycopg.connect(dsn, autocommit=True) as conn:
                migrate(conn)
                delay = _seconds_until_next_refresh(conn)
                if delay > 0:
                    run_row = conn.execute(
                        "SELECT id FROM topic_runs ORDER BY id DESC LIMIT 1"
                    ).fetchone()
                    if run_row is not None:
                        rid = int(run_row[0])
                        with OllamaNamer() as namer:
                            named = label_run(conn, rid, namer)
                            if named > 0:
                                namer.unload()
                    log.info("topics are fresh; next refresh in %.1f h", delay / 3600)
        except Exception:
            log.exception("pre-refresh check failed; retrying shortly")
            stop_event.wait(60)
            continue

        if delay > 0:
            if stop_event.wait(delay):
                return
            continue

        try:
            embedder = get_embedder()
            with (
                psycopg.connect(dsn, autocommit=True) as conn,
                OaiClient(contact=os.environ.get("ARXIV_ATLAS_CONTACT")) as client,
                OllamaNamer() as namer,
            ):
                refresh(conn, client, embedder, namer=namer)
        except Exception:
            # Nothing is lost: the next pass resumes where this one stopped.
            log.exception("refresh failed; trying again at the next one")
        stop_event.wait(REFRESH_EVERY)


def _seconds_until_next_refresh(conn: psycopg.Connection) -> float:
    """Zero when no run exists or the latest run is at least 24 hours old."""
    row = conn.execute("SELECT created_at FROM topic_runs ORDER BY id DESC LIMIT 1").fetchone()
    if row is None or not isinstance(row[0], datetime):
        return 0.0
    age = (datetime.now(UTC) - row[0].astimezone(UTC)).total_seconds()
    return float(max(0.0, REFRESH_EVERY - age))
