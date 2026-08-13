"""Gemini stage that turns a topic into parallel research requests."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from gemini_client import generate_structured
from research_types import Gap, SubQuery


class _Plan(BaseModel):
    sub_queries: list[SubQuery] = Field(min_length=1, max_length=5)


def planner(topic: str, prior_gaps: list[Gap] | None = None, *, client: Any | None = None, model: str | None = None) -> list[SubQuery]:
    """Produce at most five diverse tool calls, scoped to gaps on a retry."""
    retry_context = ""
    if prior_gaps:
        rendered_gaps = "\n".join(
            f"- {gap.description} (preferred tool: {gap.related_tool or 'any'})" for gap in prior_gaps
        )
        retry_context = (
            "This is a retry. Plan ONLY queries that directly address these unresolved gaps; "
            "do not repeat broad coverage already collected:\n" + rendered_gaps
        )
    prompt = f"""You are the planning stage of a research agent.
Topic: {topic}

Create 1 to 5 independent, precise sub-queries. Select `tavily` for current web
evidence, `arxiv` for academic papers, and `maths_mcp` only for a concrete
calculation, statistical operation, unit conversion, or matrix operation.
Use different tools when they improve the evidence. Do not choose maths_mcp for
general factual research. Every id must be unique and concise.
{retry_context}
Return only the requested JSON structure."""
    return generate_structured(_Plan, prompt, client=client, model=model).sub_queries
