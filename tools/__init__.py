"""External research-tool adapters and their shared dispatcher."""

from __future__ import annotations

class ToolExecutionError(RuntimeError):
    """Raised when a configured external tool cannot produce a result."""


from . import arxiv, maths_mcp, tavily


async def run_tool(sub_query, round_number: int = 1):
    """Run the adapter selected by ``sub_query.tool``.

    Failures are intentionally allowed to propagate.  The orchestrator runs
    calls with ``return_exceptions=True`` and records a per-query error without
    discarding successful work from the same round.
    """

    adapters = {
        "tavily": tavily.run,
        "arxiv": arxiv.run,
        "maths_mcp": maths_mcp.run,
    }
    try:
        adapter = adapters[sub_query.tool]
    except KeyError as exc:
        raise ToolExecutionError(f"Unsupported tool: {sub_query.tool!r}") from exc
    return await adapter(sub_query, round_number=round_number)


__all__ = ["ToolExecutionError", "run_tool"]
