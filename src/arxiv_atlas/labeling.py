"""Short human-readable names for topics, generated locally with Ollama.

c-TF-IDF keywords distinguish topics well for machines, but "diffusion language, dlms,
masked diffusion" reads better in a dashboard as "Masked Diffusion Language Models".
Labeling is optional and resumable: if Ollama is unavailable, topics stay unnamed and the
UI falls back to their keywords.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import time
from collections.abc import Callable, Sequence
from types import TracebackType
from typing import Protocol

import httpx
import psycopg

DEFAULT_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3.5:4b"

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_PREFIX = re.compile(r"^(?:topic|title|name|label)\s*:\s*", re.IGNORECASE)
_BULLET = re.compile(r"^[\d.\-*•]+\s+")

log = logging.getLogger(__name__)


class TopicNamer(Protocol):
    def name(self, keywords: Sequence[str], titles: Sequence[str]) -> str: ...


class OllamaNamer:
    """Calls a local Ollama server to turn keywords and sample titles into a 2-5 word name."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._base_url = (base_url or os.environ.get("OLLAMA_URL") or DEFAULT_URL).rstrip("/")
        self.model = model or os.environ.get("OLLAMA_MODEL") or DEFAULT_MODEL
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout)
        self._calls = 0

    def __enter__(self) -> OllamaNamer:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._owns_client:
            self._client.close()

    def name(self, keywords: Sequence[str], titles: Sequence[str]) -> str:
        return self._ask(_build_prompt(keywords, titles))

    def unload(self) -> None:
        """Ask Ollama to evict the model from VRAM/RAM right after a labeling pass."""
        with contextlib.suppress(httpx.HTTPError):
            self._client.post(
                f"{self._base_url}/api/chat",
                json={"model": self.model, "messages": [], "keep_alive": 0},
            )

    def _ask(self, prompt: str) -> str:
        self._calls += 1
        # Periodically flush Ollama's hybrid recurrent prompt cache so RAM stays bounded
        # without reloading GPU weights too frequently.
        keep_alive: str | int = 0 if self._calls % 40 == 0 else "2m"
        response = self._client.post(
            f"{self._base_url}/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "think": False,
                "keep_alive": keep_alive,
                "options": {"temperature": 0.1, "num_predict": 24, "num_ctx": 1024},
            },
        )
        response.raise_for_status()
        body = response.json()
        message = body.get("message") or {}
        raw = str(message.get("content") or body.get("response") or "")
        label = _clean_label(raw)
        if not label:
            raise ValueError(f"empty label from {self.model!r}: {raw!r}")
        return label


def label_run(
    conn: psycopg.Connection,
    run_id: int,
    namer: TopicNamer,
    sample_titles: int = 6,
    on_progress: Callable[[int, int], None] | None = None,
) -> int:
    """Name every unlabeled topic in `run_id`; returns how many were named.

    Saves each label as soon as it arrives so an interrupted pass resumes cleanly.
    Stops quietly if Ollama cannot be reached.
    """
    pending = conn.execute(
        """SELECT topic_id, keywords
           FROM topics
           WHERE run_id = %s AND label IS NULL
           ORDER BY topic_id""",
        (run_id,),
    ).fetchall()
    if not pending:
        return 0
    total = len(pending)
    if on_progress is not None:
        on_progress(0, total)
    labeled = 0
    for topic_id, keywords in pending:
        title_rows = conn.execute(
            """SELECT p.title
               FROM paper_topics pt
               JOIN papers p ON p.arxiv_id = pt.arxiv_id
               WHERE pt.run_id = %s AND pt.topic_id = %s
               ORDER BY pt.fitted DESC, p.published_at DESC
               LIMIT %s""",
            (run_id, topic_id, sample_titles),
        ).fetchall()
        titles = [str(row[0]) for row in title_rows]
        try:
            label = namer.name(keywords, titles)
        except httpx.HTTPStatusError as exc:
            # Transient 5xx (e.g. brief RAM spike in Ollama): retry once, then skip this topic.
            log.warning(
                "transient Ollama HTTP error on topic %d (%s); retrying once", topic_id, exc
            )
            time.sleep(2.0)
            try:
                label = namer.name(keywords, titles)
            except httpx.HTTPError as retry_exc:
                log.warning("skipping topic %d after retry failed (%s)", topic_id, retry_exc)
                continue
        except httpx.HTTPError as exc:
            log.warning(
                "Ollama unreachable after naming %d/%d topics (%s); keeping keywords as fallback",
                labeled,
                total,
                exc,
            )
            break
        except ValueError as exc:
            log.warning("skipping empty label for topic %d: %s", topic_id, exc)
            continue
        conn.execute(
            "UPDATE topics SET label = %s WHERE run_id = %s AND topic_id = %s",
            (label, run_id, topic_id),
        )
        labeled += 1
        if on_progress is not None:
            on_progress(labeled, total)
        if labeled % 25 == 0 or labeled == total:
            log.info("named %d/%d topics", labeled, total)
    return labeled


def _build_prompt(keywords: Sequence[str], titles: Sequence[str]) -> str:
    kw_line = ", ".join(keywords[:10])
    title_lines = "\n".join(f"- {t.strip()}" for t in titles if t.strip())
    return (
        "Give a concise 2 to 5 word English title for this research topic.\n"
        "Use canonical academic terminology for the research area, not a single paper or "
        "benchmark name. Reply with ONLY the title.\n\n"
        f"Keywords: {kw_line}\n"
        f"Recent papers:\n{title_lines}\n\n"
        "Title:"
    )


def _clean_label(raw: str) -> str:
    text = _THINK_BLOCK.sub("", raw).strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    line = _PREFIX.sub("", lines[0])
    line = _BULLET.sub("", line)
    line = line.strip(" \t\"'`*.:;\u2013\u2014-")
    line = " ".join(line.split())
    return line[:80]
