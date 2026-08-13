"""Shared Pydantic models for the research workflow."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ToolName = Literal["tavily", "arxiv", "maths_mcp"]


class SubQuery(BaseModel):
    id: str = Field(description="A stable short identifier unique within the round.")
    text: str = Field(min_length=1)
    tool: ToolName


class ToolResult(BaseModel):
    sub_query_id: str
    tool: str
    round: int = Field(ge=1)
    raw: dict[str, Any] = Field(default_factory=dict)
    source_url: str | None = None
    error: str | None = None


class Claim(BaseModel):
    claim: str = Field(min_length=1)
    sources: list[str] = Field(default_factory=list)


class AggregatedDoc(BaseModel):
    claims: list[Claim] = Field(default_factory=list)


class Gap(BaseModel):
    description: str = Field(min_length=1)
    related_tool: ToolName | None = None


class CriticVerdict(BaseModel):
    score: float = Field(ge=0, le=1)
    gaps: list[Gap] = Field(default_factory=list)
    suggested_requery: str | None = None


class RunState(BaseModel):
    topic: str = Field(min_length=1)
    round: int = Field(default=1, ge=1)
    sub_queries: list[SubQuery] = Field(default_factory=list)
    results: list[ToolResult] = Field(default_factory=list)
    aggregated: AggregatedDoc | None = None
    critic_verdict: CriticVerdict | None = None
    final_answer: str | None = None
