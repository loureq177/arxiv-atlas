"""Topic labeling with Ollama (unit tests with fake transport + DB persistence tests)."""

import httpx
import pytest

from arxiv_atlas.labeling import OllamaNamer, _clean_label, label_run


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('"Diffusion Image Generation."', "Diffusion Image Generation"),
        (
            "<think>some reasoning\nmore</think>\nTopic: Graph Neural Networks",
            "Graph Neural Networks",
        ),
        ("1. **RL for LLM Reasoning**\nExtra explanation", "RL for LLM Reasoning"),
        ("   \n  ", ""),
    ],
)
def test_clean_label_strips_formatting_and_thinking(raw, expected):
    assert _clean_label(raw) == expected


def test_ollama_namer_posts_prompt_and_cleans_response():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = request.read().decode()
        return httpx.Response(
            200, json={"message": {"content": '"Reinforcement Learning for Reasoning."'}}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with OllamaNamer(base_url="http://ollama:11434/", model="qwen3.5:4b", client=client) as namer:
        result = namer.name(["grpo", "reasoning"], ["DeepSeek-R1: Incentivizing Reasoning"])

    assert result == "Reinforcement Learning for Reasoning"
    assert seen["url"] == "http://ollama:11434/api/chat"
    assert "qwen3.5:4b" in seen["body"]


def test_ollama_namer_rejects_empty_response():
    client = httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"response": "   "}))
    )
    with (
        OllamaNamer(base_url="http://ollama:11434", client=client) as namer,
        pytest.raises(ValueError, match="empty label"),
    ):
        namer.name(["a"], ["Title"])


def test_label_run_names_only_unlabeled_topics_and_handles_outage(db):
    run_id = db.execute(
        "INSERT INTO topic_runs (model, published_since, params, sample_size)"
        " VALUES ('m', '2020-01-01', '{}', 2) RETURNING id"
    ).fetchone()[0]
    db.execute(
        "INSERT INTO topics (run_id, topic_id, size, keywords, label) VALUES"
        " (%s, 0, 1, ARRAY['already'], 'Existing Name'),"
        " (%s, 1, 1, ARRAY['graph', 'gnn'], NULL),"
        " (%s, 2, 1, ARRAY['diffusion'], NULL)",
        (run_id, run_id, run_id),
    )
    for arxiv_id, topic_id, title in [("2601.00001", 1, "Graph Paper"), ("2601.00002", 2, "Diff")]:
        db.execute(
            """INSERT INTO papers (arxiv_id, title, abstract, authors, primary_category,
                                   categories, published_at, updated_at, num_versions,
                                   oai_datestamp)
               VALUES (%s, %s, 'a', 'A', 'cs.LG', ARRAY['cs.LG'], '2026-01-10', '2026-01-10',
                       1, '2026-01-10')""",
            (arxiv_id, title),
        )
        db.execute(
            "INSERT INTO paper_topics (run_id, arxiv_id, topic_id, x, y, fitted)"
            " VALUES (%s, %s, %s, 0, 0, true)",
            (run_id, arxiv_id, topic_id),
        )

    class FlakyNamer:
        def __init__(self) -> None:
            self.calls: list[tuple[list[str], list[str]]] = []

        def name(self, keywords, titles) -> str:
            self.calls.append((list(keywords), list(titles)))
            if len(self.calls) == 2:
                raise httpx.ConnectError("ollama down")
            return "Graph Neural Networks"

    namer = FlakyNamer()
    assert label_run(db, run_id, namer) == 1
    assert namer.calls[0] == (["graph", "gnn"], ["Graph Paper"])

    rows = db.execute(
        "SELECT topic_id, label FROM topics WHERE run_id = %s ORDER BY topic_id", (run_id,)
    ).fetchall()
    assert rows == [(0, "Existing Name"), (1, "Graph Neural Networks"), (2, None)]
