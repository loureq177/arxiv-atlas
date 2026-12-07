"""Monthly paper counts per topic, read from a topic run."""

from __future__ import annotations

import numpy as np
import psycopg

from arxiv_atlas.trends.growth import MonthlyCounts


def monthly_counts(conn: psycopg.Connection, run_id: int) -> MonthlyCounts:
    """Papers per topic and month of first publication (UTC) in the run."""
    rows = conn.execute(
        """SELECT date_trunc('month', p.published_at AT TIME ZONE 'UTC')::date,
                  pt.topic_id, count(*)
           FROM paper_topics pt
           JOIN papers p ON p.arxiv_id = pt.arxiv_id
           WHERE pt.run_id = %s
           GROUP BY 1, 2""",
        (run_id,),
    ).fetchall()
    months = sorted({month for month, _, _ in rows})
    topic_ids = sorted({topic for _, topic, _ in rows if topic is not None})
    column = {month: i for i, month in enumerate(months)}
    row = {topic: i for i, topic in enumerate(topic_ids)}
    counts = np.zeros((len(topic_ids), len(months)), dtype=np.int_)
    totals = np.zeros(len(months), dtype=np.int_)
    for month, topic, n in rows:
        totals[column[month]] += n
        if topic is not None:
            counts[row[topic], column[month]] = n
    return MonthlyCounts(months, topic_ids, counts, totals)
