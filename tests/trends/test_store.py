"""Monthly counts against a real PostgreSQL; see tests/conftest.py."""

from datetime import date

from arxiv_atlas.trends.store import monthly_counts

# (published_at, topic_id): the last one is 1 February in UTC.
PAPERS = [
    ("2026-01-05", 0),
    ("2026-01-20", 0),
    ("2026-02-03", 1),
    ("2026-02-10", None),
    ("2026-01-31 23:30-02", 0),
]


def test_counts_papers_per_topic_and_utc_month(db):
    run_id = db.execute(
        "INSERT INTO topic_runs (model, published_since, params, sample_size)"
        " VALUES ('m', '2020-01-01', '{}', 0) RETURNING id"
    ).fetchone()[0]
    for topic_id in (0, 1):
        db.execute(
            "INSERT INTO topics (run_id, topic_id, size, keywords) VALUES (%s, %s, 0, '{}')",
            (run_id, topic_id),
        )
    for i, (published, topic) in enumerate(PAPERS):
        db.execute(
            """INSERT INTO papers (arxiv_id, title, abstract, authors, primary_category,
                                   categories, published_at, updated_at, num_versions,
                                   oai_datestamp)
               VALUES (%s, 't', 'a', 'A', 'cs.LG', ARRAY['cs.LG'], %s, %s, 1, '2026-03-01')""",
            (str(i), published, published),
        )
        db.execute(
            "INSERT INTO paper_topics (run_id, arxiv_id, topic_id, x, y, fitted)"
            " VALUES (%s, %s, %s, 0, 0, true)",
            (run_id, str(i), topic),
        )

    counts = monthly_counts(db, run_id)

    assert counts.months == [date(2026, 1, 1), date(2026, 2, 1)]
    assert counts.topic_ids == [0, 1]
    assert counts.counts.tolist() == [[2, 1], [0, 1]]
    assert counts.totals.tolist() == [2, 3]
