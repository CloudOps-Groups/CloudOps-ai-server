from collections.abc import AsyncIterator
import ipaddress
import json
from urllib.parse import urlsplit

import httpx

from app.config import (
    OLLAMA_CHAT_CONNECT_TIMEOUT_SECONDS,
    OLLAMA_CHAT_POOL_TIMEOUT_SECONDS,
    OLLAMA_CHAT_READ_TIMEOUT_SECONDS,
    OLLAMA_CHAT_WRITE_TIMEOUT_SECONDS,
    OLLAMA_DEFAULT_MODEL,
    OLLAMA_DISCOVERY_CONNECT_TIMEOUT_SECONDS,
    OLLAMA_DISCOVERY_POOL_TIMEOUT_SECONDS,
    OLLAMA_DISCOVERY_READ_TIMEOUT_SECONDS,
    OLLAMA_DISCOVERY_WRITE_TIMEOUT_SECONDS,
)
from .base import (
    AIProvider,
    AIResponse,
    ProviderErrorType,
    StreamEvent,
    StreamFinal,
    StreamText,
    ToolCall,
)


async def _get_validated_base_url(value: str | None) -> str:
    if not value:
        raise ValueError(
            "Ollama HTTPS base URL is not configured"
        )

    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname.lower() if parsed.hostname else None
        port = parsed.port
    except ValueError as error:
        raise ValueError("Invalid Ollama HTTPS base URL") from error

    if (
        parsed.scheme != "https"
        or not hostname
        or parsed.username
        or parsed.password
        or (port is not None and port != 443)
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
        or "." not in hostname
        or hostname == "localhost"
        or hostname.endswith((".localhost", ".local", ".internal"))
    ):
        raise ValueError(
            "Ollama requires a public HTTPS base URL without a path"
        )

    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        raise ValueError(
            "Ollama URL must use a public hostname, not an IP address"
        )

    return f"https://{hostname}" + (":443" if port == 443 else "")


def _ollama_timeout() -> httpx.Timeout:
    return httpx.Timeout(
        connect=OLLAMA_CHAT_CONNECT_TIMEOUT_SECONDS,
        read=OLLAMA_CHAT_READ_TIMEOUT_SECONDS,
        write=OLLAMA_CHAT_WRITE_TIMEOUT_SECONDS,
        pool=OLLAMA_CHAT_POOL_TIMEOUT_SECONDS,
    )


def _parse_tool_calls(
    calls: list[dict],
    start_index: int = 0,
) -> list[ToolCall]:
    tool_calls: list[ToolCall] = []

    for offset, call in enumerate(calls):
        function = call.get(
            "function",
            {},
        )

        tool_calls.append(
            ToolCall(
                id=f"ollama-call-{start_index + offset}",
                name=function.get(
                    "name",
                    "",
                ),
                arguments=function.get(
                    "arguments",
                    {},
                ),
            )
        )

    return tool_calls


def _translate_request_error(error: Exception) -> ValueError:
    if isinstance(error, httpx.ConnectError):
        return ValueError(
            f"{ProviderErrorType.PROVIDER_UNAVAILABLE.value}: "
            "Ollama is not running. "
            "Please start Ollama and try again."
        )

    if isinstance(error, httpx.TimeoutException):
        return ValueError(
            f"{ProviderErrorType.PROVIDER_UNAVAILABLE.value}: "
            "Unable to connect to Ollama. "
            "Please make sure Ollama is running."
        )

    if isinstance(error, httpx.HTTPStatusError):
        if error.response.status_code == 404:
            return ValueError(
                f"{ProviderErrorType.MODEL_NOT_FOUND.value}: "
                "The selected Ollama model was not found."
            )

        return ValueError(
            f"{ProviderErrorType.UNKNOWN.value}: "
            "Ollama request failed."
        )

    return ValueError(
        f"{ProviderErrorType.UNKNOWN.value}: "
        "Ollama request failed."
    )


class OllamaProvider(AIProvider):

    async def chat(
        self,
        messages: list[dict],
        model: str | None = None,
        api_key: str | None = None,
        tools: list[dict] | None = None,
    ) -> AIResponse:
        base_url = await _get_validated_base_url(api_key)
        selected_model = model or OLLAMA_DEFAULT_MODEL

        payload: dict = {
            "model": selected_model,
            "messages": messages,
            "stream": False,
        }

        if tools:
            payload["tools"] = tools

        try:
            async with httpx.AsyncClient(
                timeout=_ollama_timeout(),
            ) as client:
                response = await client.post(
                    f"{base_url}/api/chat",
                    json=payload,
                )

                response.raise_for_status()

                data = response.json()
                message = data.get("message", {})

                return AIResponse(
                    content=message.get(
                        "content",
                        "",
                    ),
                    tool_calls=_parse_tool_calls(
                        message.get("tool_calls", [])
                    ),
                )

        except (
            httpx.ConnectError,
            httpx.TimeoutException,
            httpx.HTTPStatusError,
        ) as error:
            raise _translate_request_error(error) from error

    async def stream_chat(
        self,
        messages: list[dict],
        model: str | None = None,
        api_key: str | None = None,
        tools: list[dict] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        base_url = await _get_validated_base_url(api_key)
        selected_model = model or OLLAMA_DEFAULT_MODEL

        payload: dict = {
            "model": selected_model,
            "messages": messages,
            "stream": True,
        }

        if tools:
            payload["tools"] = tools

        content_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        try:
            async with httpx.AsyncClient(
                timeout=_ollama_timeout(),
            ) as client:
                async with client.stream(
                    "POST",
                    f"{base_url}/api/chat",
                    json=payload,
                ) as response:
                    response.raise_for_status()

                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue

                        try:
                            data = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        message = data.get("message", {}) or {}
                        text = message.get("content", "")

                        if text:
                            content_parts.append(text)
                            yield StreamText(text)

                        calls = message.get("tool_calls") or []

                        if calls:
                            tool_calls.extend(
                                _parse_tool_calls(
                                    calls,
                                    start_index=len(tool_calls),
                                )
                            )

                        if data.get("done"):
                            break

        except (
            httpx.ConnectError,
            httpx.TimeoutException,
            httpx.HTTPStatusError,
        ) as error:
            raise _translate_request_error(error) from error

        yield StreamFinal(
            AIResponse(
                content="".join(content_parts),
                tool_calls=tool_calls,
            )
        )

    async def get_models(
        self,
        api_key: str | None = None,
    ) -> list[dict]:
        base_url = await _get_validated_base_url(api_key)

        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(
                    connect=OLLAMA_DISCOVERY_CONNECT_TIMEOUT_SECONDS,
                    read=OLLAMA_DISCOVERY_READ_TIMEOUT_SECONDS,
                    write=OLLAMA_DISCOVERY_WRITE_TIMEOUT_SECONDS,
                    pool=OLLAMA_DISCOVERY_POOL_TIMEOUT_SECONDS,
                ),
            ) as client:
                response = await client.get(
                    f"{base_url}/api/tags",
                )

                response.raise_for_status()

                data = response.json()

                return [
                    {
                        "id": model["name"],
                        "name": model["name"],
                    }
                    for model in data.get(
                        "models",
                        [],
                    )
                ]

        except httpx.ConnectError:
            raise ValueError(
                f"{ProviderErrorType.PROVIDER_UNAVAILABLE.value}: "
                "Ollama is not running. "
                "Please start Ollama and try again."
            )

        except httpx.TimeoutException:
            raise ValueError(
                f"{ProviderErrorType.PROVIDER_UNAVAILABLE.value}: "
                "Ollama is not responding. "
                "Please try again."
            )

        except httpx.HTTPStatusError:
            raise ValueError(
                f"{ProviderErrorType.UNKNOWN.value}: "
                "Ollama model discovery failed."
            )
