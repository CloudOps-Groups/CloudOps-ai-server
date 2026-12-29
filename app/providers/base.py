from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from enum import Enum
import json
from typing import Any


class ProviderErrorType(str, Enum):
    INVALID_API_KEY = "invalid_api_key"
    RATE_LIMIT = "rate_limit"
    QUOTA_EXCEEDED = "quota_exceeded"
    MODEL_NOT_FOUND = "model_not_found"
    ACCESS_DENIED = "access_denied"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    UNKNOWN = "unknown"


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

    # Provider-specific metadata that must survive
    # the tool-calling round trip.
    metadata: dict[str, Any] = field(
        default_factory=dict
    )


@dataclass
class AIResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(
        default_factory=list
    )


@dataclass
class StreamText:
    """A new piece of assistant text as it arrives."""

    text: str


@dataclass
class StreamFinal:
    """The completed assistant turn (text + any tool calls)."""

    response: AIResponse


StreamEvent = StreamText | StreamFinal


class ToolCallAccumulator:
    """
    Reassemble streamed tool-call fragments (OpenAI-compatible APIs).

    Deltas are keyed by their ``index``. ``id`` and ``name`` usually arrive
    once, while ``arguments`` arrive in JSON fragments that must be
    concatenated before parsing.
    """

    def __init__(self) -> None:
        self._calls: dict[int, dict[str, str]] = {}

    def add(
        self,
        index: int,
        call_id: str | None = None,
        name: str | None = None,
        arguments: str | None = None,
    ) -> None:
        entry = self._calls.setdefault(
            index,
            {"id": "", "name": "", "arguments": ""},
        )

        if call_id:
            entry["id"] = call_id

        if name and not entry["name"]:
            entry["name"] = name

        if arguments:
            entry["arguments"] += arguments

    def to_tool_calls(
        self,
        id_prefix: str = "call",
    ) -> list[ToolCall]:
        tool_calls: list[ToolCall] = []

        for index in sorted(self._calls):
            entry = self._calls[index]

            try:
                parsed = json.loads(
                    entry["arguments"] or "{}"
                )
            except json.JSONDecodeError:
                parsed = {}

            if not isinstance(parsed, dict):
                parsed = {}

            tool_calls.append(
                ToolCall(
                    id=entry["id"] or f"{id_prefix}-{index}",
                    name=entry["name"],
                    arguments=parsed,
                )
            )

        return tool_calls


class AIProvider(ABC):

    @abstractmethod
    async def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        api_key: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> AIResponse:
        pass

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        api_key: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """
        Yield text deltas as they are generated, then one final response.

        Providers that do not support native streaming fall back to
        :meth:`chat` and emit the whole response at once.
        """
        response = await self.chat(
            messages=messages,
            model=model,
            api_key=api_key,
            tools=tools,
        )

        yield StreamFinal(response)

    async def generate(
        self,
        message: str,
        model: str | None = None,
        api_key: str | None = None,
    ) -> str:
        response = await self.chat(
            messages=[
                {
                    "role": "user",
                    "content": message,
                }
            ],
            model=model,
            api_key=api_key,
        )

        return response.content

    @abstractmethod
    async def get_models(
        self,
        api_key: str | None = None,
    ) -> list[dict]:
        pass
