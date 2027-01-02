from typing import Any

from app.tools.mcp.discovery import discover_mcp_tools
from .adapter import KubernetesMCPAdapter
from .tool_bridge import create_kubernetes_tool


async def discover_kubernetes_mcp_tools(
    credentials: dict[str, Any],
):
    adapter = KubernetesMCPAdapter(credentials)
    return await discover_mcp_tools(adapter, create_kubernetes_tool)
