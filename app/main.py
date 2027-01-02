import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
import json
import traceback

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.config import MAX_TOOL_ROUNDS
from app.providers import (
    get_provider,
    get_provider_metadata,
)
from app.providers.base import (
    AIProvider,
    AIResponse,
    StreamFinal,
    StreamText,
    ToolCall,
)
from app.tools.loader import discover_integrations
from app.tools.manager import (
    get_selected_tools,
    get_user_integration_catalog,
    build_selected_integration_tools,
    close_user_tools,
)
from app.tools.selector import select_integrations
from app.tools.tool_selector import select_tools
from app.tools.registry import execute_tool, get_model_tools
from app.context.routes import router as context_router

from app.rca import (
    RCARequestData,
    prepare_rca,
    stream_rca,
)

import asyncio

from app.tools.custom_mcp import (
    build_custom_mcp_headers,
    discover_custom_mcp_tools,
    normalize_mcp_url,
)


app = FastAPI(title="CloudOps AI Server")

app.include_router(context_router)
discover_integrations()


class ChatRequest(BaseModel):
    userId: str
    message: str
    provider: str | None = None
    model: str | None = None
    api_key: str | None = None
    ollama_base_url: str | None = None

    tool_credentials: dict[
        str,
        dict[str, object],
    ] = {}

    context: list[dict] = []


class TitleRequest(BaseModel):
    userId: str
    message: str
    provider: str | None = None
    model: str | None = None
    api_key: str | None = None
    ollama_base_url: str | None = None


class RCARequest(BaseModel):
    userId: str
    symptom: str
    service: str | None = None
    startedAt: str | None = None
    lookbackMinutes: int = 60
    provider: str | None = None
    model: str | None = None
    api_key: str | None = None
    ollama_base_url: str | None = None
    tool_credentials: dict[str, dict[str, object]] = {}
    context: list[dict] = []

class MCPTestRequest(BaseModel):
    mcp_url: str
    auth_type: str = "none"
    auth_config: dict[str, object] = {}
    credentials: dict[str, object] = {}


@dataclass
class PreparedChat:
    provider: AIProvider
    provider_api_key: str | None
    messages: list[dict]
    model: str | None
    user_id: str
    selected_integrations: list
    selected_tools: list
    model_tools: list
    connections: list = field(default_factory=list)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "ai-server",
    }


@app.get("/api/providers")
async def get_providers():
    return {
        "providers": get_provider_metadata()
    }


@app.get("/api/models/{provider_name}")
async def get_models(
    provider_name: str,
    authorization: str | None = Header(
        default=None
    ),
    x_ollama_base_url: str | None = Header(
        default=None
    ),
):
    try:
        api_key = x_ollama_base_url if provider_name == "ollama" else None

        if provider_name != "ollama" and authorization and authorization.startswith(
            "Bearer "
        ):
            api_key = authorization[7:]

        provider = get_provider(
            provider_name
        )

        models = await provider.get_models(
            api_key=api_key,
        )

        return {
            "provider": provider_name,
            "models": models,
        }

    except ValueError as error:
        return {
            "error": str(error),
        }

    except Exception as error:
        print(
            f"Model discovery error: {error}"
        )

        return {
            "error": "Failed to fetch models",
        }


def _flatten_exception_messages(error: BaseException) -> list[str]:
    if isinstance(error, BaseExceptionGroup):
        messages: list[str] = []
        for exc in error.exceptions:
            messages.extend(_flatten_exception_messages(exc))
        return messages
    return [str(error) or type(error).__name__]


def _exception_detail(error: Exception) -> str:
    if isinstance(error, BaseExceptionGroup):
        parts = _flatten_exception_messages(error)[:3]
        return "; ".join(parts) or type(error).__name__
    return str(error) or type(error).__name__


def _log_ai_error(error: Exception) -> None:
    print("\n========== CLOUDOPS AI ERROR ==========")
    print(f"Error type: {type(error).__name__}")
    print(f"Error message: {error!r}")
    if isinstance(error, BaseExceptionGroup):
        print(f"Error details: {_exception_detail(error)}")

    traceback.print_exception(
        type(error),
        error,
        error.__traceback__,
    )

    print("=======================================\n")


def _build_user_content(request: ChatRequest) -> str:
    context_text = ""

    if request.context:
        print("RETRIEVED CONTEXT:", request.context)

        context_parts = []

        for item in request.context:
            content = item.get("content", "")
            if not content:
                continue

            metadata = item.get("metadata", {}) or {}

            if isinstance(metadata, str):
                try:
                    metadata = json.loads(metadata)
                except json.JSONDecodeError:
                    metadata = {}

            if not isinstance(metadata, dict):
                metadata = {}

            role = metadata.get("role", "unknown")

            if role == "user":
                label = "USER"
            elif role == "assistant":
                label = "ASSISTANT"
            else:
                label = "CONTEXT"

            context_parts.append(
                f"[{label}]\n{content}"
            )

        context_text = "\n\n".join(context_parts)

    if not context_text:
        return request.message

    return (
        "Relevant context from this conversation is provided below.\n\n"
        "Important rules:\n"
        "- Treat statements labeled [USER] as statements made by the user.\n"
        "- Treat statements labeled [ASSISTANT] as previous assistant responses, "
        "which may be incorrect and must not be treated as authoritative facts.\n"
        "- Use the relevant [USER] information to answer the current request.\n\n"
        f"{context_text}\n\n"
        "Current user request:\n\n"
        f"{request.message}"
    )


async def _prepare_chat(
    request: ChatRequest,
) -> PreparedChat:
    provider = get_provider(
        request.provider
    )
    provider_api_key = request.api_key

    if (request.provider or "ollama") == "ollama":
        provider_api_key = request.ollama_base_url

    # ==================================================
    # STAGE 1
    # Select relevant integration(s)
    # ==================================================

    integration_catalog = (
        get_user_integration_catalog(
            tool_credentials=(
                request.tool_credentials
            ),
        )
    )

    selected_integrations = (
        await select_integrations(
            provider=provider,
            message=request.message,
            integrations=integration_catalog,
            model=request.model,
            api_key=provider_api_key,
        )
    )

    print(
        "Stage 1 selected integrations:",
        selected_integrations,
    )

    messages: list[dict] = [
        {
            "role": "user",
            "content": _build_user_content(request),
        }
    ]

    if not selected_integrations:
        return PreparedChat(
            provider=provider,
            provider_api_key=provider_api_key,
            messages=messages,
            model=request.model,
            user_id=request.userId,
            selected_integrations=[],
            selected_tools=[],
            model_tools=[],
        )

    connections: list = []

    try:
        # ==================================================
        # Discover ONLY selected integration(s)
        # ==================================================

        tools, connections = (
            await build_selected_integration_tools(
                selected_provider_ids=(
                    selected_integrations
                ),
                tool_credentials=(
                    request.tool_credentials
                ),
            )
        )

        # ==================================================
        # STAGE 2
        # Select relevant tool(s)
        # ==================================================

        selected_tool_ids = await select_tools(
            provider=provider,
            message=request.message,
            tools=tools,
            model=request.model,
            api_key=provider_api_key,
        )

        print(
            "Stage 2 selected tools:",
            selected_tool_ids,
        )

        # ==================================================
        # STAGE 3
        # Expose full definitions ONLY for selected tools
        # ==================================================

        selected_tools = get_selected_tools(
            tools=tools,
            selected_tool_ids=selected_tool_ids,
        )

        print(
            "Stage 3 tools exposed to model:",
            [
                tool.id
                for tool in selected_tools
            ],
        )

        model_tools = get_model_tools(
            selected_tools
        )

    except BaseException:
        await close_user_tools(connections)
        raise

    return PreparedChat(
        provider=provider,
        provider_api_key=provider_api_key,
        messages=messages,
        model=request.model,
        user_id=request.userId,
        selected_integrations=selected_integrations,
        selected_tools=selected_tools,
        model_tools=model_tools,
        connections=connections,
    )


def _assistant_tool_message(
    response: AIResponse,
) -> dict:
    assistant_tool_calls = []

    for tool_call in response.tool_calls:
        assistant_tool_call = {
            "id": tool_call.id,
            "type": "function",
            "function": {
                "name": tool_call.name,
                "arguments": json.dumps(
                    tool_call.arguments
                ),
            },
        }

        # Preserve provider-specific metadata such
        # as Gemini's thought_signature.
        if tool_call.metadata:
            assistant_tool_call["metadata"] = (
                tool_call.metadata
            )

        assistant_tool_calls.append(
            assistant_tool_call
        )

    return {
        "role": "assistant",
        "content": response.content,
        "tool_calls": assistant_tool_calls,
    }


async def _execute_tool_call(
    tool_call: ToolCall,
    selected_tools,
    user_id: str,
):
    return await execute_tool(
        tool_id=_resolve_tool_id(
            selected_tools,
            tool_call.name,
        ),
        arguments=tool_call.arguments,
        user_id=user_id,
        tools=selected_tools,
    )


@app.post("/api/chat")
async def chat(request: ChatRequest):
    connections = []

    try:
        prepared = await _prepare_chat(request)
        connections = prepared.connections

        # ==================================================
        # No integration required
        # ==================================================

        if not prepared.selected_integrations:
            response = await prepared.provider.chat(
                messages=prepared.messages,
                model=prepared.model,
                api_key=prepared.provider_api_key,
                tools=None,
            )

            return {
                "response": response.content,
            }

        # ==================================================
        # Tool-calling loop
        # ==================================================

        for _ in range(MAX_TOOL_ROUNDS):
            response = await prepared.provider.chat(
                messages=prepared.messages,
                model=prepared.model,
                api_key=prepared.provider_api_key,
                tools=prepared.model_tools or None,
            )

            if not response.tool_calls:
                return {
                    "response": response.content,
                }

            prepared.messages.append(
                _assistant_tool_message(response)
            )

            for tool_call in response.tool_calls:
                result = await _execute_tool_call(
                    tool_call,
                    prepared.selected_tools,
                    prepared.user_id,
                )

                prepared.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_call.name,
                        "content": json.dumps(
                            result,
                            default=str,
                        ),
                    }
                )

        raise HTTPException(
            status_code=502,
            detail=(
                "AI tool-calling loop exceeded "
                f"{MAX_TOOL_ROUNDS} rounds"
            ),
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except HTTPException:
        raise

    except Exception as error:
        _log_ai_error(error)
        detail = _exception_detail(error)
        raise HTTPException(
            status_code=502,
            detail=f"AI request failed: {detail}",
        )

    finally:
        await close_user_tools(
            connections
        )


def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload, default=str)}\n\n"


async def _stream_chat_events(
    prepared: PreparedChat,
) -> AsyncIterator[str]:
    try:
        if not prepared.selected_integrations:
            async for event in prepared.provider.stream_chat(
                messages=prepared.messages,
                model=prepared.model,
                api_key=prepared.provider_api_key,
                tools=None,
            ):
                if isinstance(event, StreamText):
                    yield _sse_event(
                        {
                            "type": "token",
                            "content": event.text,
                        }
                    )
                elif isinstance(event, StreamFinal):
                    yield _sse_event(
                        {
                            "type": "done",
                            "response": event.response.content,
                        }
                    )
            return

        for _ in range(MAX_TOOL_ROUNDS):
            final_response: AIResponse | None = None

            async for event in prepared.provider.stream_chat(
                messages=prepared.messages,
                model=prepared.model,
                api_key=prepared.provider_api_key,
                tools=prepared.model_tools or None,
            ):
                if isinstance(event, StreamText):
                    yield _sse_event(
                        {
                            "type": "token",
                            "content": event.text,
                        }
                    )
                elif isinstance(event, StreamFinal):
                    final_response = event.response

            if final_response is None:
                raise RuntimeError(
                    "AI provider stream ended without a final response"
                )

            if not final_response.tool_calls:
                yield _sse_event(
                    {
                        "type": "done",
                        "response": final_response.content,
                    }
                )
                return

            prepared.messages.append(
                _assistant_tool_message(final_response)
            )

            for tool_call in final_response.tool_calls:
                yield _sse_event(
                    {
                        "type": "tool_start",
                        "id": tool_call.id,
                        "name": tool_call.name,
                    }
                )

                try:
                    result = await _execute_tool_call(
                        tool_call,
                        prepared.selected_tools,
                        prepared.user_id,
                    )
                except Exception as tool_error:
                    _log_ai_error(tool_error)
                    err_msg = str(tool_error) or type(tool_error).__name__
                    yield _sse_event(
                        {
                            "type": "tool_result",
                            "id": tool_call.id,
                            "name": tool_call.name,
                            "ok": False,
                            "error": err_msg,
                        }
                    )
                    prepared.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "name": tool_call.name,
                            "content": json.dumps(
                                {
                                    "ok": False,
                                    "error": err_msg,
                                },
                                default=str,
                            ),
                        }
                    )
                    continue

                yield _sse_event(
                    {
                        "type": "tool_result",
                        "id": tool_call.id,
                        "name": tool_call.name,
                        "ok": True,
                    }
                )

                prepared.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_call.name,
                        "content": json.dumps(
                            result,
                            default=str,
                        ),
                    }
                )

        yield _sse_event(
            {
                "type": "error",
                "message": (
                    "AI tool-calling loop exceeded "
                    f"{MAX_TOOL_ROUNDS} rounds"
                ),
            }
        )

    except asyncio.CancelledError:
        raise

    except HTTPException as error:
        yield _sse_event(
            {
                "type": "error",
                "message": str(error.detail),
            }
        )

    except ValueError as error:
        yield _sse_event(
            {
                "type": "error",
                "message": str(error),
            }
        )

    except Exception as error:
        _log_ai_error(error)
        detail = _exception_detail(error)
        yield _sse_event(
            {
                "type": "error",
                "message": f"AI request failed: {detail}",
            }
        )

    finally:
        await close_user_tools(
            prepared.connections
        )


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest):
    try:
        prepared = await _prepare_chat(request)
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )
    except HTTPException:
        raise
    except Exception as error:
        _log_ai_error(error)
        detail = _exception_detail(error)
        raise HTTPException(
            status_code=502,
            detail=f"AI request failed: {detail}",
        )

    return StreamingResponse(
        _stream_chat_events(prepared),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _resolve_tool_id(
    tools,
    model_tool_name: str,
) -> str:
    for tool in tools:
        function = tool.model_definition.get(
            "function",
            {},
        )

        if function.get("name") == model_tool_name:
            return tool.id

    raise ValueError(
        f"Model requested unknown tool: "
        f"{model_tool_name}"
    )


@app.post("/api/rca/stream")
async def rca_stream(request: RCARequest):
    try:
        prepared = await prepare_rca(
            RCARequestData(
                user_id=request.userId,
                symptom=request.symptom,
                service=request.service,
                started_at=request.startedAt,
                lookback_minutes=request.lookbackMinutes,
                provider=request.provider,
                model=request.model,
                api_key=request.api_key,
                ollama_base_url=request.ollama_base_url,
                tool_credentials=request.tool_credentials,
                context=request.context,
            ),
            get_provider=get_provider,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except HTTPException:
        raise
    except Exception as error:
        _log_ai_error(error)
        detail = str(error) or type(error).__name__
        # Unwrap ExceptionGroup for a useful message.
        if isinstance(error, BaseExceptionGroup):
            parts = []
            for e in error.exceptions[:3]:
                parts.append(str(e) or type(e).__name__)
            detail = "; ".join(parts) or type(error).__name__
        raise HTTPException(
            status_code=502,
            detail=f"AI request failed: {detail}",
        )

    return StreamingResponse(
        stream_rca(prepared),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/tools/mcp/test")
async def test_mcp_connection(request: MCPTestRequest):
    try:
        config = {
            "__custom_mcp__": True,
            "name": "Test Connector",
            "mcp_url": normalize_mcp_url(request.mcp_url),
            "auth_type": request.auth_type,
            "auth_config": request.auth_config,
            "credentials": request.credentials,
        }
        # Validate auth/header construction early for clear errors.
        build_custom_mcp_headers(config)

        tools, adapter = await asyncio.wait_for(
            discover_custom_mcp_tools("test_connector", config),
            timeout=15,
        )
        try:
            tool_names = []
            for tool in tools[:20]:
                function = tool.model_definition.get("function", {})
                tool_names.append(function.get("name") or tool.id)
            return {
                "ok": True,
                "toolCount": len(tools),
                "tools": tool_names,
            }
        finally:
            await asyncio.wait_for(adapter.disconnect(), timeout=5)

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="MCP connection test timed out")
    except Exception as error:
        _log_ai_error(error)
        detail = "MCP connection test failed"
        # Provide a safe, non-secret hint for common failures.
        msg = str(error)
        lower = msg.lower()
        if "401" in lower or "unauthorized" in lower or "forbidden" in lower:
            detail = "MCP connection test failed: authentication rejected (check token/credentials)"
        elif "404" in lower or "not found" in lower:
            detail = "MCP connection test failed: MCP endpoint not found (check URL)"
        elif "ssl" in lower or "certificate" in lower:
            detail = "MCP connection test failed: TLS/SSL error"
        elif "name or service not known" in lower or "nodename nor servname" in lower or "dns" in lower:
            detail = "MCP connection test failed: could not resolve MCP host"
        elif "connection" in lower and ("refused" in lower or "reset" in lower or "error" in lower):
            detail = "MCP connection test failed: could not connect to MCP server"
        elif "timed out" in lower or "timeout" in lower:
            detail = "MCP connection test failed: connection timed out"
        raise HTTPException(status_code=502, detail=detail)


@app.post("/api/title")
async def generate_title(
    request: TitleRequest,
):
    try:
        provider = get_provider(
            request.provider
        )
        provider_api_key = request.api_key

        if (request.provider or "ollama") == "ollama":
            provider_api_key = request.ollama_base_url

        prompt = f"""
Generate a short, meaningful title for a chat based on the user's first message.

Requirements:
- 3 to 6 words
- Clear and specific to the user's topic
- No quotation marks
- No markdown
- No explanation
- Return only the title

User message:
{request.message}
"""

        title = await provider.generate(
            message=prompt,
            model=request.model,
            api_key=provider_api_key,
        )

        return {
            "title": title.strip(),
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception as error:
        print(
            f"Title generation error: {error}"
        )

        raise HTTPException(
            status_code=502,
            detail="AI title generation failed",
        )
