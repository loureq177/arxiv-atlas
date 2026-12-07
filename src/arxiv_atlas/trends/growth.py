"""Rank topics by how fast their share of new papers grows."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class MonthlyCounts:
    months: list[date]  # first day of each month, oldest first
    topic_ids: list[int]
    counts: NDArray[np.int_]  # papers per topic (row) and month (column)
    totals: NDArray[np.int_]  # all papers per month, with or without a topic

    def shares(self) -> NDArray[np.float64]:
        """Each topic's fraction of the month's papers."""
        return self.counts / np.maximum(self.totals, 1)


@dataclass(frozen=True, slots=True)
class Trend:
    topic_id: int
    papers: int  # in the recent period
    share: float  # in the recent period
    share_before: float  # in the baseline period
    growth: float  # share / share_before


def rank_by_growth(
    counts: MonthlyCounts, recent_months: int = 3, baseline_months: int = 12, min_papers: int = 30
) -> list[Trend]:
    """Topics with at least `min_papers` in both periods together, fastest growing first.

    Growth compares a topic's share of all papers in the last `recent_months` with its
    share in the `baseline_months` before them. Shares rather than counts, because arXiv
    itself grows every year and that would make every topic look like it is rising.
    """
    if len(counts.months) <= recent_months:
        raise ValueError(f"the run covers {len(counts.months)} months: too few to compare")
    recent = slice(-recent_months, None)
    before = slice(-recent_months - baseline_months, -recent_months)
    papers = counts.counts[:, recent].sum(axis=1)
    papers_before = counts.counts[:, before].sum(axis=1)
    # One extra paper in each period keeps a topic that did not exist before from dividing
    # by zero; such topics still rank first.
    share = (papers + 1) / counts.totals[recent].sum()
    share_before = (papers_before + 1) / counts.totals[before].sum()
    growth = share / share_before
    trends = [
        Trend(topic_id, int(papers[i]), float(share[i]), float(share_before[i]), float(growth[i]))
        for i, topic_id in enumerate(counts.topic_ids)
        if papers[i] + papers_before[i] >= min_papers
    ]
    return sorted(trends, key=lambda t: t.growth, reverse=True)
