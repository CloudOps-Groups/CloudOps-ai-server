from __future__ import annotations

from typing import Any, Awaitable, Callable

from app.tools.schema import ToolDefinition


async def discover_mcp_tools(
    adapter: Any,
    tool_factory: Callable[[Any, Any], ToolDefinition],
) -> tuple[list[ToolDefinition], Any]:
    """Connect adapter, list MCP tools, wrap them, and return adapter for reuse.

    On failure, disconnects adapter before re-raising.
    """
    try:
        await adapter.connect()
        mcp_tools = await adapter.list_tools()
        tools = [tool_factory(adapter, mcp_tool) for mcp_tool in mcp_tools]
        return tools, adapter
    except Exception:
        await adapter.disconnect()
        raise
