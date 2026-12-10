from datetime import date

import numpy as np
import pytest

from arxiv_atlas.trends.growth import MonthlyCounts, available_years, rank_by_growth, rank_by_year


def counts(rows, totals):
    months = [date(2026, m + 1, 1) for m in range(len(totals))]
    return MonthlyCounts(months, list(range(len(rows))), np.array(rows), np.array(totals))


def test_ranks_new_and_rising_topics_first():
    #        three months before          three recent months
    steady = [50, 50, 50, 50, 50, 50]
    rising = [10, 10, 10, 40, 40, 40]
    new = [0, 0, 0, 30, 30, 30]
    falling = [40, 40, 40, 10, 10, 10]
    trends = rank_by_growth(
        counts([steady, rising, new, falling], [1000] * 6), recent_months=3, baseline_months=3
    )
    assert [t.topic_id for t in trends] == [2, 1, 0, 3]
    assert trends[2].growth == pytest.approx(1)
    assert trends[0].papers == 90
    assert trends[0].share == pytest.approx(91 / 3000)


def test_growth_of_arxiv_itself_is_not_growth_of_a_topic():
    # Twice the papers overall and twice in the topic: the same share, no growth.
    (trend,) = rank_by_growth(
        counts([[49, 50, 99, 100]], [1000, 1000, 2000, 2000]), recent_months=2, baseline_months=2
    )
    assert trend.growth == pytest.approx(1)


def test_small_topics_are_left_out():
    trends = rank_by_growth(
        counts([[1, 1, 1, 9], [100, 100, 100, 100]], [1000] * 4), recent_months=1, min_papers=30
    )
    assert [t.topic_id for t in trends] == [1]


def test_needs_months_before_the_recent_ones():
    with pytest.raises(ValueError, match="too few"):
        rank_by_growth(counts([[1, 1]], [10, 10]), recent_months=2)


def test_available_years_and_rank_by_year():
    months = [date(y, m, 1) for y in (2024, 2025) for m in range(1, 13)]
    steady = [10] * 12 + [10] * 12
    surging = [2] * 12 + [20] * 12
    mc = MonthlyCounts(months, [0, 1], np.array([steady, surging]), np.array([1000] * 24))
    assert available_years(mc) == [2025]
    trends = rank_by_year(mc, 2025, min_papers=30)
    assert [t.topic_id for t in trends] == [1, 0]
    assert trends[0].papers == 240
    assert trends[1].growth == pytest.approx(1.0)
