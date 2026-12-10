from datetime import date

import numpy as np

from arxiv_atlas.evaluation.metrics import (
    backtest_trends,
    keyword_coherence_npmi,
    seed_stability,
)
from arxiv_atlas.topics.fit import FitParams
from arxiv_atlas.trends.growth import MonthlyCounts


def test_seed_stability_high_on_separated_clusters():
    rng = np.random.default_rng(0)
    centres = np.eye(3, 16, dtype=np.float32)
    parts = [c + rng.normal(0, 0.05, size=(40, 16)).astype(np.float32) for c in centres]
    vectors = np.vstack(parts)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    res = seed_stability(
        vectors,
        FitParams(n_neighbors=10, min_cluster_size=15, min_samples=5),
        seeds=(1, 2),
    )
    assert res.mean_ari_assigned > 0.95


def test_npmi_higher_for_cooccurring_keywords_than_random_mix():
    texts = [
        "graph neural networks for molecules",
        "graph neural networks on social graphs",
        "graph neural networks with message passing",
        "diffusion image denoising generation",
        "diffusion image latent generation",
        "diffusion image sampling generation",
    ]
    coherent = keyword_coherence_npmi(
        texts,
        {0: ["graph", "neural", "networks"], 1: ["diffusion", "image", "generation"]},
    )
    incoherent = keyword_coherence_npmi(
        texts,
        {0: ["graph", "diffusion", "molecules"], 1: ["neural", "image", "social"]},
    )
    assert coherent.topics_evaluated == 2
    assert coherent.mean_npmi > incoherent.mean_npmi


def test_backtest_detects_emerging_wave_without_future_leakage():
    months = [date(2024 + m // 12, m % 12 + 1, 1) for m in range(18)]
    # Topic 0 stays steady; topic 1 surges starting at month 12 (2025-01).
    steady = [50] * 18
    surge = [0] * 12 + [30, 60, 90, 120, 120, 120]
    totals = [1000] * 18
    counts = MonthlyCounts(months, [0, 1], np.array([steady, surge]), np.array(totals))

    (hit,) = backtest_trends(
        counts,
        topic_names={1: "RLVR Reasoning"},
        probes={"RLVR": 1},
        recent_months=3,
        baseline_months=12,
        min_papers=30,
    )
    assert hit.first_top10 == date(2025, 1, 1)
    assert hit.peak_rank == 1
    assert hit.peak_growth is not None
    assert hit.peak_growth > 5.0
