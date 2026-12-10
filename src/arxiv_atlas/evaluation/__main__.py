"""Run offline evaluation on the latest topic run: `uv run python -m arxiv_atlas.evaluation`."""

from __future__ import annotations

import json
import os
from datetime import date

import psycopg

from arxiv_atlas.api.queries import topic_display_name
from arxiv_atlas.cli import DEFAULT_DSN
from arxiv_atlas.evaluation.metrics import (
    backtest_trends,
    keyword_coherence_npmi,
    seed_stability,
)
from arxiv_atlas.topics.fit import FitParams
from arxiv_atlas.topics.store import TopicStore
from arxiv_atlas.trends.store import monthly_counts

# Well-known ML waves to probe in the historical trend backtest (matched by keywords/label).
DEFAULT_PROBES: dict[str, tuple[str, ...]] = {
    "RLVR / GRPO reasoning": ("grpo", "rlvr", "r1", "verifiable"),
    "3D Gaussian Splatting": ("gaussian splatting", "3dgs", "splatting"),
    "State Space / Mamba": ("mamba", "state space", "ssm"),
    "LoRA / PEFT": ("lora", "peft", "low-rank adaptation"),
    "RAG / Retrieval-Augmented": ("rag", "retrieval-augmented", "retrieval augmented"),
    "Flow Matching": ("flow matching", "rectified flow"),
}


def _match_probes(
    summary_rows: list[tuple[int, str, list[str]]],
) -> dict[str, int]:
    matched: dict[str, int] = {}
    for probe_name, needles in DEFAULT_PROBES.items():
        best_tid: int | None = None
        best_hits = 0
        for tid, name, keywords in summary_rows:
            haystack = " ".join([name.lower(), *(k.lower() for k in keywords)])
            hits = sum(1 for needle in needles if needle in haystack)
            if hits > best_hits:
                best_hits = hits
                best_tid = tid
        if best_tid is not None:
            matched[probe_name] = best_tid
    return matched


def main() -> None:
    dsn = os.environ.get("DATABASE_URL", DEFAULT_DSN)
    with psycopg.connect(dsn, autocommit=True) as conn:
        store = TopicStore(conn)
        run = store.run()
        if run is None:
            raise SystemExit("no topic run in the database")

        summary = [item for item in store.summary(run.id) if item.topic_id is not None]
        keywords_map = {
            item.topic_id: item.keywords for item in summary if item.topic_id is not None
        }
        names_map = {
            item.topic_id: topic_display_name(item.label, item.keywords, item.topic_id)
            for item in summary
            if item.topic_id is not None
        }

        # 1. Keyword coherence (NPMI) on a 50k sample of abstracts.
        sample = store.sample(run.model, run.published_since, size=50_000, seed=42)
        coherence = keyword_coherence_npmi(sample.texts, keywords_map, top_n=10)

        # 2. Seed stability (ARI) on a 20k subset with 3 seeds (bounded runtime).
        stab_sample = store.sample(run.model, run.published_since, size=20_000, seed=42)
        stability = seed_stability(
            stab_sample.vectors,
            FitParams(min_cluster_size=20),
            seeds=(42, 43, 44),
        )

        # 3. Temporal trend backtest without future leakage.
        counts = monthly_counts(conn, run.id)
        rows = [
            (item.topic_id, names_map[item.topic_id], item.keywords)
            for item in summary
            if item.topic_id is not None
        ]
        probes = _match_probes(rows)
        backtest = backtest_trends(counts, names_map, probes)

    report = {
        "run_id": run.id,
        "topic_count": len(summary),
        "coherence_npmi": {
            "topics_evaluated": coherence.topics_evaluated,
            "mean": round(coherence.mean_npmi, 4),
            "median": round(coherence.median_npmi, 4),
        },
        "seed_stability_ari": {
            "sample_size": len(stab_sample.ids),
            "seeds": stability.seeds,
            "mean_all": round(stability.mean_ari_all, 4),
            "mean_assigned": round(stability.mean_ari_assigned, 4),
            "pairs_assigned": [round(v, 4) for v in stability.pair_aris_assigned],
        },
        "trend_backtest": [
            {
                "probe": hit.probe,
                "topic_id": hit.topic_id,
                "topic_name": hit.topic_name,
                "first_top20": _fmt(hit.first_top20),
                "first_top10": _fmt(hit.first_top10),
                "peak_month": _fmt(hit.peak_month),
                "peak_rank": hit.peak_rank,
                "peak_growth": hit.peak_growth,
            }
            for hit in backtest
        ],
    }
    print(json.dumps(report, indent=2))


def _fmt(d: date | None) -> str | None:
    return d.strftime("%Y-%m") if d is not None else None


if __name__ == "__main__":
    main()
