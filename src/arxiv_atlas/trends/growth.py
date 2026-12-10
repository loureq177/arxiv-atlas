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


def available_years(counts: MonthlyCounts) -> list[int]:
    """Calendar years with enough data in both the year and the preceding year, newest first."""
    months_per_year: dict[int, int] = {}
    for month in counts.months:
        months_per_year[month.year] = months_per_year.get(month.year, 0) + 1
    return sorted(
        (
            year
            for year, n_months in months_per_year.items()
            if n_months >= 3 and months_per_year.get(year - 1, 0) >= 6
        ),
        reverse=True,
    )


def rank_by_year(counts: MonthlyCounts, year: int, min_papers: int = 30) -> list[Trend]:
    """Topics ranked by share growth in calendar `year` compared to `year - 1`."""
    cur_idx = [i for i, m in enumerate(counts.months) if m.year == year]
    prev_idx = [i for i, m in enumerate(counts.months) if m.year == year - 1]
    if not cur_idx or not prev_idx:
        raise ValueError(f"cannot compare {year} against {year - 1}: missing months")
    total_cur = int(counts.totals[cur_idx].sum())
    total_prev = int(counts.totals[prev_idx].sum())
    if total_cur <= 0 or total_prev <= 0:
        return []
    papers = counts.counts[:, cur_idx].sum(axis=1)
    papers_before = counts.counts[:, prev_idx].sum(axis=1)
    share = (papers + 1) / total_cur
    share_before = (papers_before + 1) / total_prev
    growth = share / share_before
    trends = [
        Trend(topic_id, int(papers[i]), float(share[i]), float(share_before[i]), float(growth[i]))
        for i, topic_id in enumerate(counts.topic_ids)
        if papers[i] + papers_before[i] >= min_papers
    ]
    return sorted(trends, key=lambda t: t.growth, reverse=True)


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
