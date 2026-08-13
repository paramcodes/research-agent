"""Gemini stage that assesses evidence coverage and identifies retry gaps."""

from __future__ import annotations

from typing import Any

from gemini_client import generate_structured
from research_types import AggregatedDoc, CriticVerdict


def critic(aggregated: AggregatedDoc, topic: str, *, client: Any | None = None, model: str | None = None) -> CriticVerdict:
    """Return an evidence-quality score and actionable source-aware gaps."""
    evidence = aggregated.model_dump_json(indent=2)
    prompt = f"""You are the evidence critic for a research agent.
Assess how well the evidence below answers the topic, not how polished it is.

Topic: {topic}
Evidence (claims and their supporting source URLs):
{evidence}

Give a score from 0 to 1. A score of 0.75 means the core question is answered
with adequate cited evidence. Identify only material remaining gaps. For each
gap, set related_tool to tavily, arxiv, or maths_mcp when one is clearly best.
suggested_requery must be a short, focused instruction for a single retry, or
null if no retry is useful. Never invent evidence or sources."""
    return generate_structured(CriticVerdict, prompt, client=client, model=model)
