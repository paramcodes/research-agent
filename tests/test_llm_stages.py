from critic import critic
from planner import planner
from research_types import AggregatedDoc, Claim, Gap
from summarizer import summarize


def test_planner_returns_validated_queries_and_includes_retry_scope(monkeypatch):
    captured = {}

    def fake_generate(schema, prompt, **_kwargs):
        captured["prompt"] = prompt
        return schema.model_validate({"sub_queries": [{"id": "papers", "text": "recent papers", "tool": "arxiv"}]})

    monkeypatch.setattr("planner.generate_structured", fake_generate)
    queries = planner("quantum batteries", [Gap(description="find papers", related_tool="arxiv")])
    assert queries[0].tool == "arxiv"
    assert "ONLY queries" in captured["prompt"]


def test_critic_returns_validated_verdict(monkeypatch):
    def fake_generate(schema, _prompt, **_kwargs):
        return schema.model_validate({"score": 0.8, "gaps": [], "suggested_requery": None})

    monkeypatch.setattr("critic.generate_structured", fake_generate)
    verdict = critic(AggregatedDoc(claims=[Claim(claim="A fact", sources=["https://example.com"])]), "a topic")
    assert verdict.score == 0.8


def test_summarizer_returns_the_model_answer(monkeypatch):
    def fake_generate(schema, _prompt, **_kwargs):
        return schema.model_validate({"answer": "A fact [source](https://example.com)."})

    monkeypatch.setattr("summarizer.generate_structured", fake_generate)
    assert summarize(AggregatedDoc(), "a topic").startswith("A fact")
