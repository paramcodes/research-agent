from __future__ import annotations

import asyncio

import orchestrator
from research_types import AggregatedDoc, CriticVerdict, Gap, SubQuery, ToolResult


def test_orchestrator_retries_once_and_keeps_all_results(monkeypatch) -> None:
    planned_gaps = []
    queries = [
        [SubQuery(id="first", text="initial evidence", tool="tavily")],
        [SubQuery(id="second", text="fill the gap", tool="arxiv")],
    ]

    def fake_planner(topic, prior_gaps=None):
        planned_gaps.append(prior_gaps)
        return queries[len(planned_gaps) - 1]

    async def fake_tool(query, round_number=1):
        return ToolResult(
            sub_query_id=query.id,
            tool=query.tool,
            round=round_number,
            raw={"snippet": query.text},
            source_url=f"https://source.test/{query.id}",
        )

    verdicts = [
        CriticVerdict(score=0.4, gaps=[Gap(description="missing paper", related_tool="arxiv")]),
        CriticVerdict(score=0.9, gaps=[]),
    ]
    monkeypatch.setattr(orchestrator, "planner", fake_planner)
    monkeypatch.setattr(orchestrator, "run_tool", fake_tool)
    monkeypatch.setattr(orchestrator, "critic", lambda document, topic: verdicts.pop(0))
    monkeypatch.setattr(orchestrator, "summarize", lambda document, topic: "sourced answer")

    state = asyncio.run(orchestrator.run_research("topic"))

    assert state.round == 2
    assert [result.sub_query_id for result in state.results] == ["first", "second"]
    assert planned_gaps[0] is None
    assert planned_gaps[1] == [Gap(description="missing paper", related_tool="arxiv")]
    assert state.final_answer == "sourced answer"


def test_orchestrator_records_a_single_tool_failure(monkeypatch) -> None:
    monkeypatch.setattr(
        orchestrator,
        "planner",
        lambda topic, prior_gaps=None: [
            SubQuery(id="good", text="good", tool="tavily"),
            SubQuery(id="bad", text="bad", tool="arxiv"),
        ],
    )

    async def fake_tool(query, round_number=1):
        if query.id == "bad":
            raise RuntimeError("offline")
        return ToolResult(sub_query_id=query.id, tool=query.tool, round=round_number, raw={"snippet": "usable"})

    monkeypatch.setattr(orchestrator, "run_tool", fake_tool)
    monkeypatch.setattr(orchestrator, "critic", lambda document, topic: CriticVerdict(score=1, gaps=[]))
    monkeypatch.setattr(orchestrator, "summarize", lambda document, topic: "answer")

    state = asyncio.run(orchestrator.run_research("topic"))

    assert len(state.results) == 2
    failure = next(result for result in state.results if result.sub_query_id == "bad")
    assert failure.error == "RuntimeError: offline"
    assert [claim.claim for claim in state.aggregated.claims] == ["usable"]
