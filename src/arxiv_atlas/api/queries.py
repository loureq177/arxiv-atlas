"""Read-only database queries that back the web dashboard."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any, Literal

import numpy as np
import psycopg
from pgvector import HalfVector
from pgvector.psycopg import register_vector

from arxiv_atlas.citations import ensure_topic_citations
from arxiv_atlas.embeddings.model import Vectors
from arxiv_atlas.topics.store import TopicStore
from arxiv_atlas.trends.growth import available_years, rank_by_growth, rank_by_year
from arxiv_atlas.trends.store import monthly_counts

SPARKLINE_MONTHS = 24


def topic_display_name(label: str | None, keywords: list[str], topic_id: int) -> str:
    """Human-readable topic title, falling back to its top keywords when unnamed."""
    if label:
        return label
    if keywords:
        return " · ".join(keywords[:3])
    return f"Topic {topic_id}"


def resolve_run_id(conn: psycopg.Connection, run_id: int | None = None) -> int | None:
    if run_id is not None:
        row = conn.execute("SELECT id FROM topic_runs WHERE id = %s", (run_id,)).fetchone()
        return int(row[0]) if row else None
    row = conn.execute("SELECT id FROM topic_runs ORDER BY id DESC LIMIT 1").fetchone()
    return int(row[0]) if row else None


def fetch_runs(conn: psycopg.Connection) -> list[dict[str, Any]]:
    """Every saved domain atlas in the database, newest first."""
    rows = conn.execute(
        """SELECT r.id, r.name, r.domain_keys, r.categories, r.published_since,
                  r.created_at,
                  (SELECT count(*) FROM topics t WHERE t.run_id = r.id) AS topic_count,
                  (SELECT count(*) FROM paper_topics pt WHERE pt.run_id = r.id) AS total_papers
           FROM topic_runs r
           ORDER BY r.id DESC"""
    ).fetchall()
    return [
        {
            "id": int(r[0]),
            "name": str(r[1]),
            "domain_keys": list(r[2] or []),
            "categories": list(r[3] or []),
            "published_since": r[4].isoformat(),
            "created_at": _iso(r[5]),
            "topic_count": int(r[6]),
            "total_papers": int(r[7]),
        }
        for r in rows
    ]


def fetch_overview(
    conn: psycopg.Connection,
    run_id: int | None = None,
    *,
    window: Literal["3m", "12m"] = "3m",
    year: int | None = None,
) -> dict[str, Any]:
    """Run metadata plus every topic with its size, growth ratio and sparkline."""
    runs = fetch_runs(conn)
    target_id = resolve_run_id(conn, run_id)
    if target_id is None:
        return {"run": None, "runs": runs, "months": [], "topics": []}

    run_row = conn.execute(
        """SELECT id, model, published_since, sample_size, created_at,
                  name, domain_keys, categories
           FROM topic_runs
           WHERE id = %s""",
        (target_id,),
    ).fetchone()
    if run_row is None:
        return {"run": None, "runs": runs, "months": [], "topics": []}

    rid, model, published_since, sample_size, created_at, name, domain_keys, categories = run_row
    summary = TopicStore(conn).summary(int(rid))
    total_papers = sum(item.papers for item in summary)
    unassigned = sum(item.papers for item in summary if item.topic_id is None)
    found = [item for item in summary if item.topic_id is not None]

    counts = monthly_counts(conn, int(rid))
    months = [m.strftime("%Y-%m") for m in counts.months]
    years = available_years(counts)
    shares = counts.shares()
    row_by_topic = {topic_id: i for i, topic_id in enumerate(counts.topic_ids)}

    trends_by_topic: dict[int, tuple[int, float, float, float]] = {}
    spark_slice = slice(-SPARKLINE_MONTHS, None)
    if year is not None and year in years:
        ranked = rank_by_year(counts, year)
        end_idx = max(i for i, m in enumerate(counts.months) if m.year == year) + 1
        spark_slice = slice(max(0, end_idx - SPARKLINE_MONTHS), end_idx)
        trend_window: dict[str, Any] = {
            "mode": "year",
            "year": year,
            "label": f"{year} vs {year - 1}",
            "short": str(year),
        }
    elif window == "12m" and len(counts.months) > 12:
        ranked = rank_by_growth(counts, recent_months=12, baseline_months=12)
        trend_window = {
            "mode": "12m",
            "year": None,
            "label": "12m vs prev 12m",
            "short": "12m",
        }
    else:
        ranked = rank_by_growth(counts) if len(counts.months) > 3 else []
        trend_window = {
            "mode": "3m",
            "year": None,
            "label": "3m vs 12m",
            "short": "3m",
        }

    for t in ranked:
        trends_by_topic[t.topic_id] = (t.papers, t.share, t.share_before, t.growth)

    spark_months = months[spark_slice]

    topics: list[dict[str, Any]] = []
    for item in found:
        assert item.topic_id is not None
        tid = item.topic_id
        trend = trends_by_topic.get(tid)
        sparkline = (
            [round(float(v), 6) for v in shares[row_by_topic[tid], spark_slice]]
            if tid in row_by_topic
            else []
        )
        topics.append(
            {
                "topic_id": tid,
                "name": topic_display_name(item.label, item.keywords, tid),
                "label": item.label,
                "parent_label": item.parent_label,
                "keywords": item.keywords[:10],
                "total_papers": item.papers,
                "recent_papers": trend[0] if trend else None,
                "share": round(trend[1], 6) if trend else None,
                "share_before": round(trend[2], 6) if trend else None,
                "growth": round(trend[3], 3) if trend else None,
                "sparkline": sparkline,
            }
        )

    return {
        "run": {
            "id": int(rid),
            "name": str(name),
            "domain_keys": list(domain_keys or []),
            "categories": list(categories or []),
            "model": str(model),
            "published_since": published_since.isoformat(),
            "sample_size": int(sample_size),
            "created_at": _iso(created_at),
            "total_papers": total_papers,
            "topic_count": len(found),
            "unassigned_share": round(unassigned / max(total_papers, 1), 4),
            "latest_month": months[-1] if months else None,
        },
        "runs": runs,
        "months": spark_months,
        "years": years,
        "has_yearly": len(counts.months) > 12,
        "trend_window": trend_window,
        "topics": topics,
    }


def fetch_topic_detail(
    conn: psycopg.Connection,
    topic_id: int,
    *,
    run_id: int | None = None,
    sort: Literal["recent", "citations"] = "recent",
    limit: int = 40,
    offset: int = 0,
) -> dict[str, Any] | None:
    """One topic's full monthly share series and paginated papers."""
    rid = resolve_run_id(conn, run_id)
    if rid is None:
        return None

    topic_row = conn.execute(
        """SELECT t.keywords, t.label, t.parent_label, count(pt.arxiv_id)
           FROM topics t
           LEFT JOIN paper_topics pt ON pt.run_id = t.run_id AND pt.topic_id = t.topic_id
           WHERE t.run_id = %s AND t.topic_id = %s
           GROUP BY t.keywords, t.label, t.parent_label""",
        (rid, topic_id),
    ).fetchone()
    if topic_row is None:
        return None

    keywords = list(topic_row[0])
    label = topic_row[1]
    parent_label = topic_row[2]
    total_papers = int(topic_row[3])

    if sort == "citations":
        ensure_topic_citations(conn, rid, topic_id)

    counts = monthly_counts(conn, rid)
    months = [m.strftime("%Y-%m") for m in counts.months]
    row_idx = counts.topic_ids.index(topic_id) if topic_id in counts.topic_ids else None
    if row_idx is not None:
        shares = [round(float(v), 6) for v in counts.shares()[row_idx]]
        monthly = [int(v) for v in counts.counts[row_idx]]
    else:
        shares = [0.0] * len(months)
        monthly = [0] * len(months)

    by_year: dict[int, list[int]] = {}
    for i, month in enumerate(counts.months):
        bucket = by_year.setdefault(month.year, [0, 0])
        bucket[0] += monthly[i]
        bucket[1] += int(counts.totals[i])
    yearly = [
        {
            "year": str(y),
            "papers": papers_y,
            "share": round(papers_y / max(total_y, 1), 6),
        }
        for y, (papers_y, total_y) in sorted(by_year.items())
    ]

    trend_info: dict[str, float | int | None] = {
        "recent_papers": None,
        "share": None,
        "share_before": None,
        "growth": None,
    }
    if len(counts.months) > 3:
        for t in rank_by_growth(counts):
            if t.topic_id == topic_id:
                trend_info = {
                    "recent_papers": t.papers,
                    "share": round(t.share, 6),
                    "share_before": round(t.share_before, 6),
                    "growth": round(t.growth, 3),
                }
                break

    if sort == "citations":
        paper_rows = conn.execute(
            """SELECT p.arxiv_id, p.title, p.authors, p.abstract, p.primary_category,
                      p.published_at, p.citation_count
               FROM paper_topics pt
               JOIN papers p ON p.arxiv_id = pt.arxiv_id
               WHERE pt.run_id = %s AND pt.topic_id = %s AND NOT p.is_deleted
               ORDER BY p.citation_count DESC NULLS LAST, p.published_at DESC, p.arxiv_id DESC
               LIMIT %s OFFSET %s""",
            (rid, topic_id, limit, offset),
        ).fetchall()
    else:
        paper_rows = conn.execute(
            """SELECT p.arxiv_id, p.title, p.authors, p.abstract, p.primary_category,
                      p.published_at, p.citation_count
               FROM paper_topics pt
               JOIN papers p ON p.arxiv_id = pt.arxiv_id
               WHERE pt.run_id = %s AND pt.topic_id = %s AND NOT p.is_deleted
               ORDER BY p.published_at DESC, p.arxiv_id DESC
               LIMIT %s OFFSET %s""",
            (rid, topic_id, limit, offset),
        ).fetchall()

    return {
        "run_id": rid,
        "sort": sort,
        "topic": {
            "topic_id": topic_id,
            "name": topic_display_name(label, keywords, topic_id),
            "label": label,
            "parent_label": parent_label,
            "keywords": keywords[:10],
            "total_papers": total_papers,
            **trend_info,
        },
        "months": months,
        "shares": shares,
        "counts": monthly,
        "yearly": yearly,
        "papers": [
            {
                "arxiv_id": r[0],
                "title": r[1],
                "authors": r[2],
                "abstract": r[3],
                "primary_category": r[4],
                "published_at": _day(r[5]),
                "citation_count": r[6],
            }
            for r in paper_rows
        ],
    }


def fetch_search_results(
    conn: psycopg.Connection,
    model: str,
    query_vector: Vectors,
    query_text: str,
    *,
    run_id: int | None = None,
    k: int = 20,
) -> dict[str, Any]:
    """Unified search: matching topics by name/keywords plus semantic nearest-neighbour papers."""
    register_vector(conn)
    rid = resolve_run_id(conn, run_id)

    categories: list[str] | None = None
    matching_topics: list[dict[str, Any]] = []
    if rid is not None:
        cat_row = conn.execute("SELECT categories FROM topic_runs WHERE id = %s", (rid,)).fetchone()
        if cat_row and cat_row[0]:
            categories = list(cat_row[0])

        tokens = [tok for tok in query_text.lower().split() if len(tok) >= 2]
        if tokens:
            summary = TopicStore(conn).summary(rid)
            scored: list[tuple[int, int, dict[str, Any]]] = []
            for item in summary:
                if item.topic_id is None:
                    continue
                name = topic_display_name(item.label, item.keywords, item.topic_id)
                haystack = " ".join(
                    [
                        name.lower(),
                        (item.parent_label or "").lower(),
                        *(w.lower() for w in item.keywords),
                    ]
                )
                matches = sum(1 for tok in tokens if tok in haystack)
                if matches > 0:
                    scored.append(
                        (
                            matches,
                            item.papers,
                            {
                                "topic_id": item.topic_id,
                                "name": name,
                                "parent_label": item.parent_label,
                                "keywords": item.keywords[:6],
                                "total_papers": item.papers,
                            },
                        )
                    )
            scored.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
            matching_topics = [entry[2] for entry in scored[:8]]

    rows = conn.execute(
        """SELECT p.arxiv_id, p.title, p.authors, p.abstract, p.primary_category,
                  p.published_at, 1 - (e.embedding <=> %(q)s) AS similarity,
                  pt.topic_id, t.label, t.keywords, p.citation_count
           FROM paper_embeddings e
           JOIN papers p ON p.arxiv_id = e.arxiv_id
           LEFT JOIN paper_topics pt
             ON pt.run_id = %(run_id)s AND pt.arxiv_id = p.arxiv_id
           LEFT JOIN topics t
             ON t.run_id = pt.run_id AND t.topic_id = pt.topic_id
           WHERE e.model = %(model)s
             AND NOT p.is_deleted
             AND (%(categories)s::text[] IS NULL OR p.categories && %(categories)s::text[])
           ORDER BY e.embedding <=> %(q)s
           LIMIT %(k)s""",
        {
            "q": HalfVector(query_vector),
            "model": model,
            "run_id": rid,
            "categories": categories,
            "k": k,
        },
    ).fetchall()
    hits = [
        {
            "arxiv_id": r[0],
            "title": r[1],
            "authors": r[2],
            "abstract": r[3],
            "primary_category": r[4],
            "published_at": _day(r[5]),
            "similarity": round(float(r[6]), 4),
            "topic_id": r[7],
            "topic_name": (
                topic_display_name(r[8], list(r[9] or []), int(r[7])) if r[7] is not None else None
            ),
            "citation_count": r[10],
        }
        for r in rows
    ]
    return {"query": query_text, "run_id": rid, "topics": matching_topics, "hits": hits}


def fetch_map(conn: psycopg.Connection, run_id: int | None = None) -> dict[str, Any]:
    """Columnar 2D coordinates of the fitted sample plus topic centroids for map labels."""
    rid = resolve_run_id(conn, run_id)
    if rid is None:
        return {"run_id": None, "ids": [], "x": [], "y": [], "topic": [], "centroids": []}

    rows = conn.execute(
        """SELECT pt.arxiv_id, pt.x, pt.y, pt.topic_id
           FROM paper_topics pt
           WHERE pt.run_id = %s AND pt.fitted""",
        (rid,),
    ).fetchall()
    if not rows:
        return {"run_id": rid, "ids": [], "x": [], "y": [], "topic": [], "centroids": []}

    ids = [str(r[0]) for r in rows]
    xs = [round(float(r[1]), 3) for r in rows]
    ys = [round(float(r[2]), 3) for r in rows]
    topics = [-1 if r[3] is None else int(r[3]) for r in rows]

    # Topic centroids (median is robust to scattered outliers on the 2D projection).
    x_arr = np.asarray(xs, dtype=np.float32)
    y_arr = np.asarray(ys, dtype=np.float32)
    t_arr = np.asarray(topics, dtype=np.int_)

    meta_rows = conn.execute(
        """SELECT t.topic_id, t.label, t.parent_label, t.keywords, count(pt.arxiv_id)
           FROM topics t
           JOIN paper_topics pt ON pt.run_id = t.run_id AND pt.topic_id = t.topic_id
           WHERE t.run_id = %s
           GROUP BY t.topic_id, t.label, t.parent_label, t.keywords
           ORDER BY count(pt.arxiv_id) DESC""",
        (rid,),
    ).fetchall()

    centroids: list[dict[str, Any]] = []
    for tid, label, parent_label, keywords, count in meta_rows:
        mask = t_arr == int(tid)
        if not np.any(mask):
            continue
        kw_list = list(keywords or [])
        centroids.append(
            {
                "topic_id": int(tid),
                "name": topic_display_name(label, kw_list, int(tid)),
                "parent_label": parent_label,
                "keywords": kw_list[:8],
                "x": round(float(np.median(x_arr[mask])), 3),
                "y": round(float(np.median(y_arr[mask])), 3),
                "count": int(count),
            }
        )

    return {
        "run_id": rid,
        "ids": ids,
        "x": xs,
        "y": ys,
        "topic": topics,
        "centroids": centroids,
    }


def fetch_paper(
    conn: psycopg.Connection, arxiv_id: str, run_id: int | None = None
) -> dict[str, Any] | None:
    """Single paper metadata and its topic, used when inspecting a point on the 2D map."""
    rid = resolve_run_id(conn, run_id)
    row = conn.execute(
        """SELECT p.arxiv_id, p.title, p.authors, p.abstract, p.primary_category,
                  p.categories, p.published_at, p.citation_count,
                  pt.topic_id, t.label, t.keywords
           FROM papers p
           LEFT JOIN paper_topics pt
             ON pt.run_id = %(run_id)s AND pt.arxiv_id = p.arxiv_id
           LEFT JOIN topics t
             ON t.run_id = pt.run_id AND t.topic_id = pt.topic_id
           WHERE p.arxiv_id = %(arxiv_id)s AND NOT p.is_deleted""",
        {"run_id": rid, "arxiv_id": arxiv_id},
    ).fetchone()
    if row is None:
        return None
    return {
        "arxiv_id": row[0],
        "title": row[1],
        "authors": row[2],
        "abstract": row[3],
        "primary_category": row[4],
        "categories": list(row[5]),
        "published_at": _day(row[6]),
        "citation_count": row[7],
        "topic_id": row[8],
        "topic_name": (
            topic_display_name(row[9], list(row[10] or []), int(row[8]))
            if row[8] is not None
            else None
        ),
    }


def _day(value: datetime | date | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(UTC).date().isoformat()
    return value.isoformat()


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat()
