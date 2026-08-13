from __future__ import annotations

from unittest.mock import AsyncMock, patch

import httpx
import pytest

from research_types import SubQuery
from tools import ToolExecutionError, run_tool
from tools import arxiv, maths_mcp, tavily


@pytest.mark.asyncio
async def test_tavily_normalises_search_results(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    response = httpx.Response(
        200,
        json={
            "results": [
                {
                    "title": "A result",
                    "content": "Evidence snippet",
                    "url": "https://example.test/source",
                    "score": 0.9,
                }
            ]
        },
        request=httpx.Request("POST", tavily.TAVILY_SEARCH_URL),
    )
    post = AsyncMock(return_value=response)

    with patch("httpx.AsyncClient.post", post):
        result = await tavily.run(SubQuery(id="q1", text="test", tool="tavily"), 2)

    assert result.round == 2
    assert result.source_url == "https://example.test/source"
    assert result.raw["results"][0]["snippet"] == "Evidence snippet"
    assert post.call_args.kwargs["json"]["api_key"] == "test-key"


@pytest.mark.asyncio
async def test_tavily_requires_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with pytest.raises(ToolExecutionError, match="TAVILY_API_KEY"):
        await tavily.run(SubQuery(id="q1", text="test", tool="tavily"))


@pytest.mark.asyncio
async def test_arxiv_parses_atom_response():
    response = httpx.Response(
        200,
        text="""<?xml version='1.0'?><feed xmlns='http://www.w3.org/2005/Atom'>
          <entry><id>https://arxiv.org/abs/1234.5678</id><title> A paper </title>
          <summary> An abstract </summary><published>2026-01-01T00:00:00Z</published>
          <updated>2026-01-02T00:00:00Z</updated><author><name>Ada</name></author></entry>
        </feed>""",
        request=httpx.Request("GET", arxiv.ARXIV_API_URL),
    )
    get = AsyncMock(return_value=response)
    with patch("httpx.AsyncClient.get", get):
        result = await arxiv.run(SubQuery(id="q1", text="test", tool="arxiv"))

    assert result.source_url == "https://arxiv.org/abs/1234.5678"
    assert result.raw["papers"][0]["authors"] == ["Ada"]


def test_math_default_expression_request():
    assert maths_mcp._request_from_text("2 + 2") == (
        "calc_expression",
        {"expression": "2 + 2"},
    )


def test_math_structured_request_and_bad_json():
    assert maths_mcp._request_from_text('matrix_determinant: {"matrix": [[1]]}') == (
        "matrix_determinant",
        {"matrix": [[1]]},
    )
    with pytest.raises(ToolExecutionError, match="JSON"):
        maths_mcp._request_from_text("calc_statistics: nope")


@pytest.mark.asyncio
async def test_dispatch_rejects_unknown_tool():
    query = SubQuery.model_construct(id="q1", text="test", tool="unknown")
    with pytest.raises(ToolExecutionError, match="Unsupported tool"):
        await run_tool(query)
