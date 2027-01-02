from typing import Any

from app.tools.mcp.discovery import discover_mcp_tools
from .adapter import JenkinsMCPAdapter
from .tool_bridge import create_jenkins_tool


async def discover_jenkins_mcp_tools(
    credentials: dict[str, Any],
):
    adapter = JenkinsMCPAdapter(credentials)
    return await discover_mcp_tools(adapter, create_jenkins_tool)
