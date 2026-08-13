"""arXiv Atom API adapter (no separate arXiv client dependency required)."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import httpx

from research_types import SubQuery, ToolResult

from . import ToolExecutionError

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


def _text(entry: ET.Element, tag: str) -> str:
    return (entry.findtext(f"atom:{tag}", default="", namespaces=ATOM_NS) or "").strip()


async def run(sub_query: SubQuery, round_number: int = 1) -> ToolResult:
    """Find recent/relevant arXiv papers for the planned sub-query."""

    params = {
        "search_query": f"all:{sub_query.text}",
        "start": 0,
        "max_results": 5,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            response = await client.get(ARXIV_API_URL, params=params)
            response.raise_for_status()
        root = ET.fromstring(response.text)
    except (httpx.HTTPError, ET.ParseError) as exc:
        raise ToolExecutionError(f"arXiv search failed: {exc}") from exc

    papers = []
    for entry in root.findall("atom:entry", ATOM_NS):
        paper_id = _text(entry, "id")
        authors = [
            (author.findtext("atom:name", default="", namespaces=ATOM_NS) or "").strip()
            for author in entry.findall("atom:author", ATOM_NS)
        ]
        papers.append(
            {
                "title": " ".join(_text(entry, "title").split()),
                "authors": [author for author in authors if author],
                "abstract": " ".join(_text(entry, "summary").split()),
                "published": _text(entry, "published"),
                "updated": _text(entry, "updated"),
                "url": paper_id,
            }
        )

    return ToolResult(
        sub_query_id=sub_query.id,
        tool="arxiv",
        round=round_number,
        raw={"query": sub_query.text, "papers": papers},
        source_url=papers[0]["url"] if papers else None,
    )
