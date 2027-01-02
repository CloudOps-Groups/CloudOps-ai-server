from __future__ import annotations

import base64
from typing import Any
from urllib.parse import urlparse

from app.tools.mcp.client import MCPClient
from app.tools.schema import ToolDefinition


def _is_custom_mcp_config(value: Any) -> bool:
    return isinstance(value, dict) and value.get("__custom_mcp__") is True


def get_custom_mcp_config(
    tool_credentials: dict[str, dict[str, Any]],
    provider_id: str,
) -> dict[str, Any] | None:
    value = tool_credentials.get(provider_id)
    if _is_custom_mcp_config(value):
        return value
    return None


class AuthStrategy:
    auth_type: str

    def build_headers(
        self,
        auth_config: dict[str, Any],
        credentials: dict[str, Any],
    ) -> dict[str, str]:
        raise NotImplementedError


class NoneAuthStrategy(AuthStrategy):
    auth_type = "none"

    def build_headers(self, auth_config: dict[str, Any], credentials: dict[str, Any]) -> dict[str, str]:
        return {}


class BearerAuthStrategy(AuthStrategy):
    auth_type = "bearer"

    def build_headers(self, auth_config: dict[str, Any], credentials: dict[str, Any]) -> dict[str, str]:
        token = str(credentials.get("access_token") or "").strip()
        if not token:
            raise ValueError("Access token is required")
        return {"Authorization": f"Bearer {token}"}


class BasicAuthStrategy(AuthStrategy):
    auth_type = "basic"

    def build_headers(self, auth_config: dict[str, Any], credentials: dict[str, Any]) -> dict[str, str]:
        username = str(credentials.get("username") or "").strip()
        password = str(credentials.get("password") or "")
        if not username or not password:
            raise ValueError("Username and password/token are required")
        raw = f"{username}:{password}".encode("utf-8")
        encoded = base64.b64encode(raw).decode("ascii")
        return {"Authorization": f"Basic {encoded}"}


class CustomHeaderAuthStrategy(AuthStrategy):
    auth_type = "custom_header"

    def build_headers(self, auth_config: dict[str, Any], credentials: dict[str, Any]) -> dict[str, str]:
        header_name = str(auth_config.get("headerName") or "Authorization").strip() or "Authorization"
        prefix = str(auth_config.get("valuePrefix") or "")
        value = str(credentials.get("header_value") or "").strip()
        if not value:
            raise ValueError("Header value/token is required")
        return {header_name: f"{prefix}{value}"}


AUTH_STRATEGIES: dict[str, AuthStrategy] = {
    strategy.auth_type: strategy
    for strategy in (
        NoneAuthStrategy(),
        BearerAuthStrategy(),
        BasicAuthStrategy(),
        CustomHeaderAuthStrategy(),
    )
}


def get_auth_strategy(auth_type: Any) -> AuthStrategy:
    strategy = AUTH_STRATEGIES.get(str(auth_type))
    if not strategy:
        raise ValueError(f"Unsupported custom MCP auth type: {auth_type}")
    return strategy


def build_custom_mcp_headers(config: dict[str, Any]) -> dict[str, str]:
    auth_type = config.get("auth_type")
    auth_config = config.get("auth_config") or {}
    credentials = config.get("credentials") or {}

    if not isinstance(auth_config, dict):
        auth_config = {}
    if not isinstance(credentials, dict):
        credentials = {}

    return get_auth_strategy(auth_type).build_headers(auth_config, credentials)


def normalize_mcp_url(value: Any) -> str:
    url = str(value or "").strip()
    if not url:
        raise ValueError("MCP URL is required")

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Invalid MCP URL")
    if parsed.username or parsed.password:
        raise ValueError("MCP URL must not include credentials")
    return url


class CustomMCPAdapter:
    def __init__(self, provider_id: str, config: dict[str, Any]):
        self.provider_id = provider_id
        self.config = config
        self.client: MCPClient | None = None

    async def connect(self) -> None:
        if self.client is not None:
            return

        url = normalize_mcp_url(self.config.get("mcp_url"))
        headers = build_custom_mcp_headers(self.config)
        self.client = MCPClient(url=url, headers=headers)

        try:
            await self.client.connect()
        except Exception:
            self.client = None
            raise

    async def disconnect(self) -> None:
        if self.client is None:
            return
        await self.client.disconnect()
        self.client = None

    async def list_tools(self) -> list[Any]:
        if self.client is None:
            raise RuntimeError("Custom MCP adapter is not connected")
        return await self.client.list_tools()

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        if self.client is None:
            raise RuntimeError("Custom MCP adapter is not connected")
        return await self.client.call_tool(tool_name, arguments)


def _safe_name(provider_id: str, tool_name: str) -> str:
    safe_provider = "".join(ch if ch.isalnum() else "_" for ch in provider_id)
    safe_tool = "".join(ch if ch.isalnum() else "_" for ch in tool_name)
    return f"custom_{safe_provider}_{safe_tool}"[:120]


def create_custom_mcp_tool(
    provider_id: str,
    adapter: CustomMCPAdapter,
    mcp_tool: Any,
) -> ToolDefinition:
    tool_name = mcp_tool.name
    if not tool_name:
        raise ValueError("MCP tool is missing a name")

    model_definition = {
        "type": "function",
        "function": {
            "name": _safe_name(provider_id, tool_name),
            "description": mcp_tool.description or "",
            "parameters": mcp_tool.input_schema,
        },
    }

    async def execute(arguments: dict[str, Any], user_id: str) -> Any:
        return await adapter.execute(tool_name, arguments)

    raw_definition = None
    try:
        raw_definition = mcp_tool.model_dump(by_alias=True, exclude_none=False)
    except Exception:
        raw_definition = None

    return ToolDefinition(
        id=f"{provider_id}.mcp.{tool_name}",
        provider_id=provider_id,
        source="mcp",
        model_definition=model_definition,
        execute=execute,
        requires_connection=True,
        raw_definition=raw_definition,
    )


async def discover_custom_mcp_tools(
    provider_id: str,
    config: dict[str, Any],
):
    adapter = CustomMCPAdapter(provider_id, config)
    await adapter.connect()
    mcp_tools = await adapter.list_tools()
    tools = [
        create_custom_mcp_tool(provider_id, adapter, mcp_tool)
        for mcp_tool in mcp_tools
    ]
    return tools, adapter
