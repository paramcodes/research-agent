"""Evidence aggregation with source-preserving, conservative deduplication."""

from __future__ import annotations

import re
from collections.abc import Iterable

from research_types import AggregatedDoc, Claim, ToolResult


def _normalise(value: str) -> str:
    """Produce a comparison key without changing the display text."""
    return re.sub(r"\W+", " ", value.casefold()).strip()


def _evidence_items(raw: dict) -> list[dict[str, str]]:
    """Turn each adapter's normalized response into sourceable evidence.

    Search adapters intentionally return several hits in one ``ToolResult``.
    Flattening them here prevents the first URL from being incorrectly attached
    to every result in that batch.
    """
    if raw.get("error"):
        return []

    items: list[dict[str, str]] = []
    for collection_key, text_key in (("results", "snippet"), ("papers", "abstract")):
        collection = raw.get(collection_key)
        if not isinstance(collection, list):
            continue
        for entry in collection:
            if not isinstance(entry, dict):
                continue
            text = entry.get(text_key)
            if not isinstance(text, str) or not text.strip():
                continue
            title = entry.get("title")
            claim = text.strip()
            if isinstance(title, str) and title.strip() and title not in claim:
                claim = f"{title.strip()}: {claim}"
            source = entry.get("url")
            items.append({"claim": claim, "source": source if isinstance(source, str) else ""})
        return items

    # Adapter output varies by source, but all adapters expose one of these
    # evidence-bearing fields.  Prefer the compact result fields over a full
    # response dump so the Gemini stages receive useful context.
    for key in ("claim", "snippet", "abstract", "content", "result", "text"):
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            title = raw.get("title")
            if isinstance(title, str) and title.strip() and title not in value:
                return [{"claim": f"{title}: {value.strip()}", "source": ""}]
            return [{"claim": value.strip(), "source": ""}]

    title = raw.get("title")
    if isinstance(title, str) and title.strip():
        return [{"claim": title.strip(), "source": ""}]
    # MCP results do not have a web page but should still be visible as
    # calculation evidence.  ``json.dumps`` produces a stable, concise record.
    response = raw.get("response")
    if response is not None:
        return [{"claim": f"Math MCP result: {response}", "source": ""}]
    return []


def _source(result: ToolResult) -> str | None:
    if result.source_url:
        return result.source_url
    for key in ("url", "source_url", "source", "id"):
        value = result.raw.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def aggregate(results: Iterable[ToolResult]) -> AggregatedDoc:
    """Return unique claims, retaining every known source for each claim.

    Results are intentionally treated as append-only input: callers can pass
    both rounds without losing early evidence. Tool failures do not become
    claims, but remain present in ``RunState.results`` for the UI and critic.
    """
    claims_by_key: dict[str, Claim] = {}
    for result in results:
        if result.error:
            continue
        for evidence in _evidence_items(result.raw):
            text = evidence["claim"]
            key = _normalise(text)
            if not key:
                continue
            source = evidence["source"] or _source(result)
            existing = claims_by_key.get(key)
            if existing is None:
                sources = [source] if source else []
                claims_by_key[key] = Claim(claim=text, sources=sources)
            elif source and source not in existing.sources:
                existing.sources.append(source)

    return AggregatedDoc(claims=list(claims_by_key.values()))
