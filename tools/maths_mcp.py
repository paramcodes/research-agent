"""Adapter for the hosted Math MCP server's streamable-HTTP endpoint."""

from __future__ import annotations

import json
from typing import Any

from research_types import SubQuery, ToolResult

from . import ToolExecutionError

MATH_MCP_URL = "https://math-mcp.fastmcp.app/mcp"
_ALLOWED_TOOLS = {
    "calc_expression",
    "calc_statistics",
    "calc_interest",
    "calc_units",
    "matrix_multiply",
    "matrix_transpose",
    "matrix_determinant",
    "matrix_inverse",
    "matrix_eigenvalues",
}


def _request_from_text(text: str) -> tuple[str, dict[str, Any]]:
    """Parse an optional ``tool_name: {json arguments}`` planned query.

    With no prefix, a math sub-query is treated as a safe expression.  This
    keeps the public ``SubQuery`` schema compact while allowing the planner to
    select specialised matrix/statistics tools when it has structured inputs.
    """

    candidate, separator, argument_text = text.partition(":")
    if separator and candidate.strip() in _ALLOWED_TOOLS:
        try:
            arguments = json.loads(argument_text.strip())
        except json.JSONDecodeError as exc:
            raise ToolExecutionError(
                "Math MCP structured query must be `tool_name: {JSON arguments}`"
            ) from exc
        if not isinstance(arguments, dict):
            raise ToolExecutionError("Math MCP arguments must be a JSON object")
        return candidate.strip(), arguments
    return "calc_expression", {"expression": text}


def _serialise(value: Any) -> Any:
    """Convert MCP/Pydantic response values into JSON-compatible data."""

    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "dict"):
        return value.dict()
    if isinstance(value, list):
        return [_serialise(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _serialise(item) for key, item in value.items()}
    return value


async def run(sub_query: SubQuery, round_number: int = 1) -> ToolResult:
    """Call an approved calculation/statistics/matrix tool on the hosted MCP."""

    tool_name, arguments = _request_from_text(sub_query.text)
    try:
        # Keep the package importable when this optional integration has not
        # been installed yet; requirements.txt includes the SDK for production.
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        async with streamablehttp_client(MATH_MCP_URL) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                available = await session.list_tools()
                available_names = {tool.name for tool in available.tools}
                if tool_name not in available_names:
                    raise ToolExecutionError(
                        f"Math MCP does not advertise requested tool {tool_name!r}"
                    )
                response = await session.call_tool(tool_name, arguments=arguments)
    except ToolExecutionError:
        raise
    except Exception as exc:  # MCP SDK exposes transport-specific exception types.
        raise ToolExecutionError(f"Math MCP request failed: {exc}") from exc

    raw = {
        "endpoint": MATH_MCP_URL,
        "tool": tool_name,
        "arguments": arguments,
        "response": _serialise(response),
    }
    return ToolResult(
        sub_query_id=sub_query.id,
        tool="maths_mcp",
        round=round_number,
        raw=raw,
        source_url=f"mcp://math/{tool_name}",
    )
