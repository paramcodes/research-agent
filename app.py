"""Streamlit entry point for the research agent."""

from __future__ import annotations

import asyncio
from typing import Any

import streamlit as st

from orchestrator import run_research


def _event_message(event: str, payload: dict[str, Any]) -> str:
    round_number = payload.get("round")
    prefix = f"Round {round_number}: " if round_number else ""
    if event == "round_started":
        return f"{prefix}planning research queries"
    if event == "queries_planned":
        queries = payload["queries"]
        noun = "query" if len(queries) == 1 else "queries"
        return f"{prefix}running {len(queries)} {noun} in parallel"
    if event == "tool_completed":
        query = payload["query"]
        suffix = " (failed; continuing)" if payload["failed"] else ""
        return f"{prefix}{query.tool} — {query.text}{suffix}"
    if event == "evidence_aggregated":
        return f"{prefix}aggregated {len(payload['claims'])} unique evidence items"
    if event == "critic_completed":
        verdict = payload["verdict"]
        return f"{prefix}critic score {verdict.score:.2f}"
    if event == "research_completed":
        return "Writing sourced answer"
    return event.replace("_", " ").capitalize()


def main() -> None:
    st.set_page_config(page_title="Research Agent", page_icon="🔎", layout="wide")
    st.title("Research Agent")
    st.caption("Parallel web, paper, and mathematics research with evidence tracing.")

    topic = st.text_input("Topic", placeholder="e.g. How do diffusion models work?")
    if not st.button("Research", type="primary", disabled=not topic.strip()):
        return

    with st.status("Researching…", expanded=True) as status:
        def on_event(event: str, payload: dict[str, Any]) -> None:
            st.write(_event_message(event, payload))

        try:
            state = asyncio.run(run_research(topic, event_callback=on_event))
        except Exception as exc:
            status.update(label="Research failed", state="error")
            st.exception(exc)
            return
        status.update(label="Research complete", state="complete")

    st.subheader("Answer")
    st.markdown(state.final_answer or "No answer was produced.")

    verdict = state.critic_verdict
    if verdict is not None:
        st.caption(f"Critic score: {verdict.score:.2f} · {state.round} round{'s' if state.round != 1 else ''}")
        if verdict.gaps:
            st.warning("Remaining gaps: " + "; ".join(gap.description for gap in verdict.gaps))

    with st.expander("Evidence and sources"):
        for claim in state.aggregated.claims if state.aggregated else []:
            st.markdown(f"- {claim.claim}")
            if claim.sources:
                st.caption("Sources: " + " · ".join(claim.sources))

    failures = [result for result in state.results if result.error or result.raw.get("error")]
    if failures:
        with st.expander("Tool failures"):
            for failure in failures:
                message = failure.error or str(failure.raw.get("error", "Unknown failure"))
                st.code(f"Round {failure.round} / {failure.tool}: {message}")


if __name__ == "__main__":
    main()
