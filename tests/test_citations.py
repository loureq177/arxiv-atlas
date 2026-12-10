"""OpenAlex citation lookup and PostgreSQL caching tests."""

import httpx

from arxiv_atlas.citations import ensure_topic_citations, fetch_citation_counts


def test_fetch_citation_counts_maps_published_and_arxiv_dois():
    payload = {
        "results": [
            {
                # Published in Nature: DOI is not arXiv, but landing_page_url links back.
                "ids": {"doi": "https://doi.org/10.1038/s41586-025-09422-z"},
                "cited_by_count": 20281,
                "locations": [{"landing_page_url": "http://arxiv.org/abs/2501.12948"}],
            },
            {
                "ids": {"doi": "https://doi.org/10.48550/arxiv.2312.00752"},
                "cited_by_count": 14040,
                "locations": [],
            },
        ]
    }
    client = httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
    )
    counts = fetch_citation_counts(["2501.12948", "2312.00752", "2601.99999"], client=client)
    assert counts == {"2501.12948": 20281, "2312.00752": 14040}


def test_ensure_topic_citations_caches_in_postgres_and_skips_fresh_rows(db):
    run_id = db.execute(
        "INSERT INTO topic_runs (model, published_since, params, sample_size)"
        " VALUES ('m', '2020-01-01', '{}', 2) RETURNING id"
    ).fetchone()[0]
    db.execute(
        "INSERT INTO topics (run_id, topic_id, size, keywords) VALUES (%s, 0, 2, ARRAY['a'])",
        (run_id,),
    )
    for aid in ("2501.12948", "2601.00001"):
        db.execute(
            """INSERT INTO papers (arxiv_id, title, abstract, authors, primary_category,
                                   categories, published_at, updated_at, num_versions,
                                   oai_datestamp)
               VALUES (%s, 'T', 'A', 'X', 'cs.LG', ARRAY['cs.LG'], '2025-01-20', '2025-01-20',
                       1, '2025-01-20')""",
            (aid,),
        )
        db.execute(
            "INSERT INTO paper_topics (run_id, arxiv_id, topic_id, x, y, fitted)"
            " VALUES (%s, %s, 0, 0, 0, true)",
            (run_id, aid),
        )

    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "ids": {"doi": "https://doi.org/10.48550/arxiv.2501.12948"},
                        "cited_by_count": 500,
                        "locations": [],
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert ensure_topic_citations(db, run_id, 0, client=client) == 2
    assert calls == 1
    # Second call uses cached timestamps and makes zero HTTP requests.
    assert ensure_topic_citations(db, run_id, 0, client=client) == 0
    assert calls == 1

    rows = db.execute("SELECT arxiv_id, citation_count FROM papers ORDER BY arxiv_id").fetchall()
    assert rows == [("2501.12948", 500), ("2601.00001", 0)]
