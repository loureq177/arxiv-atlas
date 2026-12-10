"""API endpoints end to end against a real PostgreSQL; see tests/conftest.py."""

from contextlib import contextmanager

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pgvector import HalfVector
from pgvector.psycopg import register_vector

from arxiv_atlas.api.app import create_app
from arxiv_atlas.embeddings.model import DIM


class FakeEmbedder:
    name = "fake-model"

    def embed_documents(self, texts):
        return np.zeros((len(texts), DIM), dtype=np.float32)

    def embed_query(self, text):
        vec = np.zeros(DIM, dtype=np.float32)
        vec[0] = 1.0 if "graph" in text.lower() else 0.0
        vec[1] = 0.0 if "graph" in text.lower() else 1.0
        return vec


@pytest.fixture
def seeded_client(db):
    register_vector(db)
    run_id = db.execute(
        "INSERT INTO topic_runs (model, published_since, params, sample_size, name, domain_keys,"
        " categories)"
        " VALUES ('fake-model', '2020-01-01', '{}', 4, 'Machine Learning', ARRAY['ml'],"
        " ARRAY['cs.LG']) RETURNING id"
    ).fetchone()[0]
    db.execute(
        "INSERT INTO topics (run_id, topic_id, size, keywords, label, parent_label) VALUES"
        " (%s, 0, 2, ARRAY['graph', 'gnn'], 'Graph Neural Networks', 'Geometric Learning'),"
        " (%s, 1, 2, ARRAY['diffusion', 'image'], NULL, 'Generative Models')",
        (run_id, run_id),
    )

    papers = [
        ("2601.00001", "Graph Intro", 0, "2026-01-15", 1.0, 2.0, [1.0, 0.0], 500),
        ("2602.00002", "Graph Scaling", 0, "2026-02-15", 1.2, 2.1, [0.98, 0.2], 12),
        ("2605.00003", "Diffusion Fast", 1, "2026-05-15", -3.0, -1.0, [0.0, 1.0], 80),
        ("2606.00004", "Diffusion Video", 1, "2026-06-15", -3.2, -1.2, [0.1, 0.99], 3),
    ]
    for arxiv_id, title, topic_id, published, x, y, prefix, cites in papers:
        vec = np.zeros(DIM, dtype=np.float32)
        vec[0], vec[1] = prefix
        db.execute(
            """INSERT INTO papers (arxiv_id, title, abstract, authors, primary_category,
                                   categories, published_at, updated_at, num_versions,
                                   oai_datestamp, citation_count, citations_updated_at)
               VALUES (%s, %s, 'Abstract text', 'Alice and Bob', 'cs.LG', ARRAY['cs.LG'],
                       %s, %s, 1, %s, %s, now())""",
            (arxiv_id, title, published, published, published, cites),
        )
        db.execute(
            "INSERT INTO paper_embeddings (arxiv_id, model, text_md5, embedding)"
            " VALUES (%s, 'fake-model', '', %s)",
            (arxiv_id, HalfVector(vec)),
        )
        db.execute(
            "INSERT INTO paper_topics (run_id, arxiv_id, topic_id, x, y, fitted)"
            " VALUES (%s, %s, %s, %s, %s, true)",
            (run_id, arxiv_id, topic_id, x, y),
        )

    @contextmanager
    def connect():
        yield db

    app = create_app(connect=connect, get_embedder=FakeEmbedder)
    return TestClient(app)


def test_overview_empty_database(db):
    @contextmanager
    def connect():
        yield db

    client = TestClient(create_app(connect=connect, get_embedder=FakeEmbedder))
    res = client.get("/api/overview")
    assert res.status_code == 200
    assert res.json() == {"run": None, "runs": [], "months": [], "topics": []}


def test_overview_and_topic_detail_sorting(seeded_client):
    res = seeded_client.get("/api/overview")
    assert res.status_code == 200
    body = res.json()
    assert body["run"]["total_papers"] == 4
    assert body["run"]["topic_count"] == 2
    assert len(body["runs"]) == 1
    by_id = {t["topic_id"]: t for t in body["topics"]}
    assert by_id[0]["name"] == "Graph Neural Networks"
    assert by_id[0]["parent_label"] == "Geometric Learning"
    assert by_id[1]["name"] == "diffusion · image"  # fallback when label is NULL

    recent = seeded_client.get("/api/topics/0?sort=recent")
    assert recent.status_code == 200
    assert [p["arxiv_id"] for p in recent.json()["papers"]] == ["2602.00002", "2601.00001"]
    assert recent.json()["yearly"] == [{"year": "2026", "papers": 2, "share": 0.5}]

    yearly_ov = seeded_client.get("/api/overview?window=12m")
    assert yearly_ov.status_code == 200
    assert (
        yearly_ov.json()["trend_window"]["mode"] == "3m"
    )  # only 6 months seeded, falls back cleanly

    cited = seeded_client.get("/api/topics/0?sort=citations")
    assert cited.status_code == 200
    assert [p["arxiv_id"] for p in cited.json()["papers"]] == ["2601.00001", "2602.00002"]
    assert cited.json()["papers"][0]["citation_count"] == 500

    assert seeded_client.get("/api/topics/999").status_code == 404


def test_unified_search_returns_matching_topics_and_semantic_hits(seeded_client):
    res = seeded_client.get("/api/search", params={"q": "graph networks", "k": 2})
    assert res.status_code == 200
    body = res.json()
    assert len(body["topics"]) == 1
    assert body["topics"][0]["name"] == "Graph Neural Networks"
    assert len(body["hits"]) == 2
    assert body["hits"][0]["arxiv_id"] == "2601.00001"
    assert body["hits"][0]["topic_name"] == "Graph Neural Networks"


def test_map_domains_and_run_deletion(seeded_client):
    res = seeded_client.get("/api/map")
    assert res.status_code == 200
    data = res.json()
    assert len(data["ids"]) == 4
    assert len(data["centroids"]) == 2
    assert "keywords" in data["centroids"][0]

    paper = seeded_client.get("/api/papers/2605.00003")
    assert paper.status_code == 200
    assert paper.json()["title"] == "Diffusion Fast"
    assert paper.json()["citation_count"] == 80

    domains = seeded_client.get("/api/domains")
    assert domains.status_code == 200
    d_body = domains.json()
    assert any(d["key"] == "q-bio" and d["featured"] for d in d_body["domains"])
    assert any(d["key"] == "q-bio.NC" and not d["featured"] for d in d_body["domains"])
    assert len(d_body["runs"]) == 1
    run_id = d_body["runs"][0]["id"]

    deleted = seeded_client.delete(f"/api/runs/{run_id}")
    assert deleted.status_code == 200
    assert seeded_client.delete(f"/api/runs/{run_id}").status_code == 404
