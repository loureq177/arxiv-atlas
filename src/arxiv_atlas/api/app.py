"""FastAPI application: read endpoints, domain build jobs, and the static web dashboard."""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from datetime import date
from pathlib import Path
from typing import Any, Literal

import psycopg
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from arxiv_atlas.api.jobs import BuildManager
from arxiv_atlas.api.queries import (
    fetch_map,
    fetch_overview,
    fetch_paper,
    fetch_runs,
    fetch_search_results,
    fetch_topic_detail,
    resolve_run_id,
)
from arxiv_atlas.domains import DEFAULT_DOMAIN_KEYS, DOMAINS
from arxiv_atlas.embeddings.model import Embedder
from arxiv_atlas.refresh import TOPICS_SINCE
from arxiv_atlas.topics.store import TopicStore

STATIC_DIR = Path(__file__).parent.parent / "web"

type ConnectionFactory = Callable[[], AbstractContextManager[psycopg.Connection]]


class BuildRequest(BaseModel):
    domain_keys: list[str] = Field(min_length=1)
    since_year: int = Field(default=2020, ge=2007, le=2026)


def _dsn_factory(dsn: str) -> ConnectionFactory:
    @contextmanager
    def connect() -> Any:
        with psycopg.connect(dsn, autocommit=True) as conn:
            yield conn

    return connect


def _cache_key(conn: psycopg.Connection, run_id: int | None) -> tuple[int, int, int, int] | None:
    """Changes whenever the target run, its labels/areas, or the list of saved runs changes."""
    rid = resolve_run_id(conn, run_id)
    if rid is None:
        return None
    row = conn.execute(
        """SELECT count(t.label), count(t.parent_label), (SELECT count(*) FROM topic_runs)
           FROM topics t
           WHERE t.run_id = %s""",
        (rid,),
    ).fetchone()
    if row is None:
        return (rid, 0, 0, 0)
    return (rid, int(row[0]), int(row[1]), int(row[2]))


def create_app(
    dsn: str | None = None,
    *,
    connect: ConnectionFactory | None = None,
    get_embedder: Callable[[], Embedder] | None = None,
    build_manager: BuildManager | None = None,
) -> FastAPI:
    """Build the FastAPI app. Pass `connect` and `get_embedder` in tests."""
    if connect is None:
        if dsn is None:
            raise ValueError("either dsn or connect must be provided")
        connect = _dsn_factory(dsn)

    init_lock = threading.Lock()
    embedder_holder: list[Embedder] = []

    def resolve_embedder() -> Embedder:
        if get_embedder is not None:
            return get_embedder()
        with init_lock:
            if not embedder_holder:
                from arxiv_atlas.embeddings.model import SentenceTransformerEmbedder

                embedder_holder.append(SentenceTransformerEmbedder())
            return embedder_holder[0]

    manager = build_manager or BuildManager(dsn, resolve_embedder)

    cache_lock = threading.Lock()
    overview_cache: dict[tuple[tuple[int, int, int, int], str, int | None], dict[str, Any]] = {}
    map_cache: dict[tuple[int, int, int, int], dict[str, Any]] = {}

    api = FastAPI(title="ArXiv Atlas", docs_url="/api/docs", openapi_url="/api/openapi.json")
    api.add_middleware(GZipMiddleware, minimum_size=1024)

    @api.exception_handler(psycopg.OperationalError)
    def _db_unavailable(_request: Request, _exc: psycopg.OperationalError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={
                "detail": (
                    "PostgreSQL is not reachable. Start it with: podman compose up -d db ollama"
                )
            },
        )

    @api.get("/api/overview")
    def overview(
        run_id: int | None = Query(default=None),
        window: Literal["3m", "12m"] = Query(default="3m"),
        year: int | None = Query(default=None, ge=2000, le=2100),
    ) -> dict[str, Any]:
        with connect() as conn:
            key = _cache_key(conn, run_id)
            cache_id = (key, window, year) if key is not None else None
            if cache_id is not None:
                with cache_lock:
                    cached = overview_cache.get(cache_id)
                    if cached is not None:
                        return dict(cached)
            data = fetch_overview(conn, run_id=run_id, window=window, year=year)
            if cache_id is not None:
                with cache_lock:
                    if len(overview_cache) >= 24:
                        overview_cache.clear()
                    overview_cache[cache_id] = data
            return data

    @api.get("/api/topics/{topic_id}")
    def topic_detail(
        topic_id: int,
        run_id: int | None = Query(default=None),
        sort: Literal["recent", "citations"] = Query(default="recent"),
        limit: int = Query(default=40, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        with connect() as conn:
            detail = fetch_topic_detail(
                conn, topic_id, run_id=run_id, sort=sort, limit=limit, offset=offset
            )
        if detail is None:
            raise HTTPException(status_code=404, detail="topic not found")
        return detail

    @api.get("/api/search")
    def search(
        q: str = Query(min_length=1, max_length=500),
        run_id: int | None = Query(default=None),
        k: int = Query(default=20, ge=1, le=100),
    ) -> dict[str, Any]:
        query_text = q.strip()
        if not query_text:
            raise HTTPException(status_code=422, detail="query cannot be blank")
        embedder = resolve_embedder()
        vector = embedder.embed_query(query_text)
        with connect() as conn:
            return fetch_search_results(conn, embedder.name, vector, query_text, run_id=run_id, k=k)

    @api.get("/api/map")
    def paper_map(run_id: int | None = Query(default=None)) -> dict[str, Any]:
        with connect() as conn:
            key = _cache_key(conn, run_id)
            if key is not None:
                with cache_lock:
                    cached = map_cache.get(key)
                    if cached is not None:
                        return dict(cached)
            data = fetch_map(conn, run_id=run_id)
            if key is not None:
                with cache_lock:
                    map_cache.clear()
                    map_cache[key] = data
            return data

    @api.get("/api/papers/{arxiv_id:path}")
    def paper_detail(arxiv_id: str, run_id: int | None = Query(default=None)) -> dict[str, Any]:
        with connect() as conn:
            paper = fetch_paper(conn, arxiv_id, run_id=run_id)
        if paper is None:
            raise HTTPException(status_code=404, detail="paper not found")
        return paper

    @api.get("/api/domains")
    def domains_overview() -> dict[str, Any]:
        with connect() as conn:
            runs = fetch_runs(conn)
        return {
            "domains": [
                {
                    "key": d.key,
                    "label": d.label,
                    "description": d.description,
                    "group": d.group,
                    "featured": d.featured,
                }
                for d in DOMAINS
            ],
            "runs": runs,
            "jobs": manager.list_jobs(),
        }

    @api.post("/api/domains/build", status_code=202)
    def start_domain_build(body: BuildRequest) -> dict[str, Any]:
        try:
            job = manager.start(body.domain_keys, date(body.since_year, 1, 1))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        return job.to_dict()

    @api.post("/api/refresh", status_code=202)
    def start_refresh() -> dict[str, Any]:
        domain_keys: list[str] = list(DEFAULT_DOMAIN_KEYS)
        since = TOPICS_SINCE
        with connect() as conn:
            row = conn.execute(
                "SELECT domain_keys, published_since FROM topic_runs ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if row is not None:
                if row[0]:
                    domain_keys = list(row[0])
                if isinstance(row[1], date):
                    since = row[1]
        try:
            job = manager.start(domain_keys, since)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        return job.to_dict()

    @api.post("/api/runs/{run_id}/refresh", status_code=202)
    def start_run_refresh(run_id: int) -> dict[str, Any]:
        with connect() as conn:
            row = conn.execute(
                "SELECT domain_keys, published_since FROM topic_runs WHERE id = %s",
                (run_id,),
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="run not found")
        domain_keys = list(row[0]) if row[0] else list(DEFAULT_DOMAIN_KEYS)
        since = row[1] if isinstance(row[1], date) else TOPICS_SINCE
        try:
            job = manager.start(domain_keys, since)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        return job.to_dict()

    @api.delete("/api/runs/{run_id}")
    def delete_run(run_id: int) -> dict[str, bool]:
        with connect() as conn:
            deleted = TopicStore(conn).delete_run(run_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="run not found")
        with cache_lock:
            overview_cache.clear()
            map_cache.clear()
        return {"deleted": True}

    if STATIC_DIR.is_dir():
        api.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

        @api.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(STATIC_DIR / "index.html")

    return api
