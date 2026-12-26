import ipaddress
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

        timeout = httpx.Timeout(
            connect=OLLAMA_CHAT_CONNECT_TIMEOUT_SECONDS,
            read=OLLAMA_CHAT_READ_TIMEOUT_SECONDS,
            write=OLLAMA_CHAT_WRITE_TIMEOUT_SECONDS,
            pool=OLLAMA_CHAT_POOL_TIMEOUT_SECONDS,
        )

        try:
            async with httpx.AsyncClient(
                timeout=timeout,
            ) as client:
                response = await client.post(
                    f"{base_url}/api/chat",
                    json=payload,
                )

                response.raise_for_status()

                data = response.json()
                message = data.get("message", {})

                tool_calls: list[ToolCall] = []

                for index, call in enumerate(
                    message.get("tool_calls", [])
                ):
                    function = call.get(
                        "function",
                        {},
                    )

                    tool_calls.append(
                        ToolCall(
                            id=f"ollama-call-{index}",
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

                content = message.get(
                    "content",
                    "",
                )

                return AIResponse(
                    content=content,
                    tool_calls=tool_calls,
                )

        except httpx.ConnectError:
            raise ValueError(
                f"{ProviderErrorType.PROVIDER_UNAVAILABLE.value}: "
                "Ollama is not running. "
                "Please start Ollama and try again."
            )

        except httpx.TimeoutException:
            raise ValueError(
                f"{ProviderErrorType.PROVIDER_UNAVAILABLE.value}: "
                "Unable to connect to Ollama. "
                "Please make sure Ollama is running."
            )

        except httpx.HTTPStatusError as error:
            if error.response.status_code == 404:
                raise ValueError(
                    f"{ProviderErrorType.MODEL_NOT_FOUND.value}: "
                    "The selected Ollama model was not found."
                )

            raise ValueError(
                f"{ProviderErrorType.UNKNOWN.value}: "
                "Ollama request failed."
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