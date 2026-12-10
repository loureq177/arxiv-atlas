"""Evaluation metrics for discovered topics and trend ranking.

Three complementary checks:
1. Seed stability (Adjusted Rand Index across UMAP+HDBSCAN random seeds): do different
   random seeds discover the same clusters?
2. Keyword coherence (Normalized Pointwise Mutual Information): do a topic's top keywords
   actually co-occur in the same papers?
3. Trend backtest: slicing monthly counts at each past month without future leakage, when
   would `rank_by_growth` have first surfaced major ML waves?
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
from numpy.typing import NDArray

from arxiv_atlas.embeddings.model import Vectors
from arxiv_atlas.topics.fit import FitParams, fit_topics
from arxiv_atlas.topics.keywords import _without_latex
from arxiv_atlas.trends.growth import MonthlyCounts, rank_by_growth


@dataclass(frozen=True, slots=True)
class StabilityResult:
    seeds: list[int]
    mean_ari_all: float
    mean_ari_assigned: float
    pair_aris_assigned: list[float]


@dataclass(frozen=True, slots=True)
class CoherenceResult:
    topics_evaluated: int
    mean_npmi: float
    median_npmi: float


@dataclass(frozen=True, slots=True)
class BacktestHit:
    probe: str
    topic_id: int
    topic_name: str
    first_top20: date | None
    first_top10: date | None
    peak_month: date | None
    peak_rank: int | None
    peak_growth: float | None


def seed_stability(
    vectors: Vectors,
    params: FitParams,
    seeds: Sequence[int] = (42, 43, 44),
) -> StabilityResult:
    """Measure clustering agreement (ARI) across independent random seeds."""
    from sklearn.metrics import adjusted_rand_score

    runs: list[NDArray[np.int_]] = [
        fit_topics(vectors, replace(params, seed=seed)).labels for seed in seeds
    ]
    all_aris: list[float] = []
    assigned_aris: list[float] = []
    for a, b in itertools.combinations(runs, 2):
        all_aris.append(float(adjusted_rand_score(a, b)))
        both = (a >= 0) & (b >= 0)
        if np.any(both):
            assigned_aris.append(float(adjusted_rand_score(a[both], b[both])))
    return StabilityResult(
        seeds=list(seeds),
        mean_ari_all=float(np.mean(all_aris)) if all_aris else 0.0,
        mean_ari_assigned=float(np.mean(assigned_aris)) if assigned_aris else 0.0,
        pair_aris_assigned=assigned_aris,
    )


def keyword_coherence_npmi(
    texts: Sequence[str],
    topic_keywords_map: dict[int, list[str]],
    top_n: int = 10,
) -> CoherenceResult:
    """Mean and median pairwise NPMI of each topic's top keywords on `texts`.

    NPMI lies in [-1, 1]: 0 means words appear independently, positive values mean they
    co-occur in the same abstracts more often than chance.
    """
    from sklearn.feature_extraction.text import CountVectorizer

    vocab = sorted({w for words in topic_keywords_map.values() for w in words[:top_n]})
    if not vocab or not texts:
        return CoherenceResult(topics_evaluated=0, mean_npmi=0.0, median_npmi=0.0)

    vectorizer = CountVectorizer(
        vocabulary=vocab,
        preprocessor=_without_latex,
        ngram_range=(1, 2),
        binary=True,
    )
    doc_term = vectorizer.transform(texts)
    n_docs = len(texts)
    # Co-occurrence counts between every pair of vocabulary terms across documents.
    cooccur = (doc_term.T @ doc_term).toarray()
    doc_freq = np.diag(cooccur)
    index = {term: i for i, term in enumerate(vocab)}
    eps = 1e-12

    scores: list[float] = []
    for words in topic_keywords_map.values():
        idxs = [index[w] for w in words[:top_n] if w in index and doc_freq[index[w]] > 0]
        if len(idxs) < 2:
            continue
        pair_scores: list[float] = []
        for i, j in itertools.combinations(idxs, 2):
            p_i = doc_freq[i] / n_docs
            p_j = doc_freq[j] / n_docs
            p_ij = cooccur[i, j] / n_docs
            if p_ij <= 0:
                pair_scores.append(-1.0)
            else:
                pmi = math.log((p_ij + eps) / (p_i * p_j))
                pair_scores.append(pmi / (-math.log(p_ij + eps)))
        scores.append(float(np.mean(pair_scores)))

    if not scores:
        return CoherenceResult(topics_evaluated=0, mean_npmi=0.0, median_npmi=0.0)
    return CoherenceResult(
        topics_evaluated=len(scores),
        mean_npmi=float(np.mean(scores)),
        median_npmi=float(np.median(scores)),
    )


def backtest_trends(
    counts: MonthlyCounts,
    topic_names: dict[int, str],
    probes: dict[str, int],
    recent_months: int = 3,
    baseline_months: int = 12,
    min_papers: int = 30,
) -> list[BacktestHit]:
    """Replay `rank_by_growth` month by month and find when each probe topic surfaced.

    At each month `m`, only data up to and including `m` is visible to the ranker.
    `probes` maps a human description (e.g. "GRPO / RLVR") to a `topic_id`.
    """
    first_top20: dict[int, date | None] = dict.fromkeys(probes.values())
    first_top10: dict[int, date | None] = dict.fromkeys(probes.values())
    peak_rank: dict[int, int | None] = dict.fromkeys(probes.values())
    peak_growth: dict[int, float | None] = dict.fromkeys(probes.values())
    peak_month: dict[int, date | None] = dict.fromkeys(probes.values())

    targets = set(probes.values())
    for end in range(recent_months + 1, len(counts.months) + 1):
        sliced = MonthlyCounts(
            months=counts.months[:end],
            topic_ids=counts.topic_ids,
            counts=counts.counts[:, :end],
            totals=counts.totals[:end],
        )
        as_of = sliced.months[-1]
        ranked = rank_by_growth(
            sliced,
            recent_months=recent_months,
            baseline_months=baseline_months,
            min_papers=min_papers,
        )
        for rank, trend in enumerate(ranked, start=1):
            tid = trend.topic_id
            if tid not in targets:
                continue
            if rank <= 20 and first_top20[tid] is None:
                first_top20[tid] = as_of
            if rank <= 10 and first_top10[tid] is None:
                first_top10[tid] = as_of
            best_g = peak_growth[tid]
            if best_g is None or trend.growth > best_g:
                peak_growth[tid] = trend.growth
                peak_rank[tid] = rank
                peak_month[tid] = as_of

    return [
        BacktestHit(
            probe=probe,
            topic_id=tid,
            topic_name=topic_names.get(tid, f"Topic {tid}"),
            first_top20=first_top20[tid],
            first_top10=first_top10[tid],
            peak_month=peak_month[tid],
            peak_rank=peak_rank[tid],
            peak_growth=round(g, 2) if (g := peak_growth[tid]) is not None else None,
        )
        for probe, tid in probes.items()
    ]
