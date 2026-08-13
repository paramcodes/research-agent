"""The bounded, fault-tolerant research loop."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from typing import Any

from aggregator import aggregate
from critic import critic
from planner import planner
from research_types import RunState, SubQuery, ToolResult
from summarizer import summarize
from tools import run_tool

MAX_ROUNDS = 2
PASS_THRESHOLD = 0.75

# event name, JSON-like details.  Kept deliberately lightweight so callers do
# not need a framework-specific dependency (the Streamlit UI renders it live).
EventCallback = Callable[[str, dict[str, Any]], None]


def _emit(callback: EventCallback | None, event: str, **details: Any) -> None:
    if callback is not None:
        callback(event, details)


def _error_result(sub_query: SubQuery, round_number: int, exc: BaseException) -> ToolResult:
    return ToolResult(
        sub_query_id=sub_query.id,
        tool=sub_query.tool,
        round=round_number,
        raw={"error": f"{type(exc).__name__}: {exc}"},
        error=f"{type(exc).__name__}: {exc}",
    )


async def _run_one(sub_query: SubQuery, round_number: int) -> ToolResult:
    """Run the selected adapter while keeping the dispatcher easy to mock."""
    outcome = run_tool(sub_query, round_number=round_number)
    if inspect.isawaitable(outcome):
        return await outcome
    return outcome


async def run_research(topic: str, event_callback: EventCallback | None = None) -> RunState:
    """Research ``topic`` in no more than two evidence-preserving rounds."""
    normalized_topic = topic.strip()
    if not normalized_topic:
        raise ValueError("A research topic is required.")

    state = RunState(topic=normalized_topic)
    _emit(event_callback, "research_started", topic=normalized_topic)

    while state.round <= MAX_ROUNDS:
        prior_gaps = state.critic_verdict.gaps if state.critic_verdict else None
        _emit(event_callback, "round_started", round=state.round, prior_gaps=prior_gaps or [])

        state.sub_queries = planner(normalized_topic, prior_gaps)
        _emit(event_callback, "queries_planned", round=state.round, queries=state.sub_queries)

        raw_outcomes = await asyncio.gather(
            *(_run_one(query, state.round) for query in state.sub_queries),
            return_exceptions=True,
        )
        round_results: list[ToolResult] = []
        for query, outcome in zip(state.sub_queries, raw_outcomes, strict=True):
            result = outcome if isinstance(outcome, ToolResult) else _error_result(query, state.round, outcome)
            round_results.append(result)
            _emit(
                event_callback,
                "tool_completed",
                round=state.round,
                query=query,
                result=result,
                failed=bool(result.error or "error" in result.raw),
            )
        state.results.extend(round_results)

        state.aggregated = aggregate(state.results)
        _emit(event_callback, "evidence_aggregated", round=state.round, claims=state.aggregated.claims)

        state.critic_verdict = critic(state.aggregated, normalized_topic)
        _emit(event_callback, "critic_completed", round=state.round, verdict=state.critic_verdict)

        if state.critic_verdict.score >= PASS_THRESHOLD or state.round == MAX_ROUNDS:
            break
        state.round += 1

    # The loop always aggregates at least once, barring a programmer error in
    # a stage; this assertion communicates that invariant to type checkers.
    assert state.aggregated is not None
    state.final_answer = summarize(state.aggregated, normalized_topic)
    _emit(event_callback, "research_completed", state=state)
    return state
