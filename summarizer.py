"""Gemini stage that writes the final source-grounded research answer."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from gemini_client import generate_structured
from research_types import AggregatedDoc


class _Summary(BaseModel):
    answer: str = Field(min_length=1, description="Markdown answer with inline source links.")


def summarize(aggregated: AggregatedDoc, topic: str, *, client: Any | None = None, model: str | None = None) -> str:
    """Write Markdown using only claims and sources supplied by aggregation."""
    evidence = aggregated.model_dump_json(indent=2)
    prompt = f"""You are the final synthesis stage of a research agent.
Answer the user's topic clearly and concisely in Markdown.

Topic: {topic}
Verified evidence:
{evidence}

Use ONLY the supplied claims. Cite every factual statement with its supplied
source URLs using Markdown links. If the evidence does not answer a part of the
topic, say that it remains unresolved rather than guessing. Do not fabricate
citations, facts, or URLs. Return an answer body only."""
    return generate_structured(_Summary, prompt, client=client, model=model).answer
