from typing import Any

from app.tools.mcp.discovery import discover_mcp_tools
from .adapter import GitHubMCPAdapter
from .tool_bridge import create_github_tool


async def discover_github_mcp_tools(
    credentials: dict[str, Any],
):
    adapter = GitHubMCPAdapter(credentials)
    return await discover_mcp_tools(adapter, create_github_tool)
