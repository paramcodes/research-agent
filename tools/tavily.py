"""Tavily web-search adapter."""

from __future__ import annotations

import os
from typing import Any

import httpx

from research_types import SubQuery, ToolResult

from . import ToolExecutionError

TAVILY_SEARCH_URL = "https://api.tavily.com/search"


async def run(sub_query: SubQuery, round_number: int = 1) -> ToolResult:
    """Search Tavily and return a compact, source-preserving payload."""

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ToolExecutionError("TAVILY_API_KEY is not configured")

    payload = {
        "api_key": api_key,
        "query": sub_query.text,
        "search_depth": "advanced",
        "max_results": 5,
        "include_answer": False,
        "include_raw_content": False,
    }
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.post(TAVILY_SEARCH_URL, json=payload)
            response.raise_for_status()
            data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise ToolExecutionError(f"Tavily search failed: {exc}") from exc

    results: list[dict[str, Any]] = []
    for item in data.get("results", []):
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        if not isinstance(url, str) or not url:
            continue
        results.append(
            {
                "title": str(item.get("title", "")),
                "snippet": str(item.get("content", "")),
                "url": url,
                "score": item.get("score"),
            }
        )

    return ToolResult(
        sub_query_id=sub_query.id,
        tool="tavily",
        round=round_number,
        raw={"query": sub_query.text, "results": results},
        source_url=results[0]["url"] if results else None,
    )
