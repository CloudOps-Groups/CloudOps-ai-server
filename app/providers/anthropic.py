from collections.abc import AsyncIterator
import json

from anthropic import AsyncAnthropic, APIStatusError

from app.config import ANTHROPIC_DEFAULT_MODEL, ANTHROPIC_MAX_TOKENS
from .base import (
    AIProvider,
    AIResponse,
    ProviderErrorType,
    StreamEvent,
    StreamFinal,
    StreamText,
    ToolCall,
)


def _translate_status_error(error: APIStatusError) -> ValueError:
    if error.status_code in (401, 403):
        return ValueError(
            f"{ProviderErrorType.INVALID_API_KEY.value}: "
            "Anthropic API key is invalid or unauthorized"
        )

    if error.status_code == 429:
        return ValueError(
            f"{ProviderErrorType.RATE_LIMIT.value}: "
            "Anthropic rate limit or quota exceeded"
        )

    if error.status_code == 404:
        return ValueError(
            f"{ProviderErrorType.MODEL_NOT_FOUND.value}: "
            "The selected Anthropic model was not found or is unavailable"
        )

    return ValueError(
        f"{ProviderErrorType.UNKNOWN.value}: "
        "Anthropic request failed"
    )


def _build_request(
    messages: list[dict],
    model: str | None,
    tools: list[dict] | None,
) -> dict:
    anthropic_messages: list[dict] = []

    for message in messages:
        role = message["role"]

        if role == "tool":
            anthropic_messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": message[
                                "tool_call_id"
                            ],
                            "content": message[
                                "content"
                            ],
                        }
                    ],
                }
            )
            continue

        if role == "assistant" and message.get(
            "tool_calls"
        ):
            content: list[dict] = []

            if message.get("content"):
                content.append(
                    {
                        "type": "text",
                        "text": message["content"],
                    }
                )

            for call in message["tool_calls"]:
                content.append(
                    {
                        "type": "tool_use",
                        "id": call["id"],
                        "name": call["function"]["name"],
                        "input": json.loads(
                            call["function"]["arguments"]
                        ),
                    }
                )

            anthropic_messages.append(
                {
                    "role": "assistant",
                    "content": content,
                }
            )
            continue

        anthropic_messages.append(
            {
                "role": role,
                "content": message.get(
                    "content",
                    "",
                ),
            }
        )

    anthropic_tools: list[dict] = []

    for tool in tools or []:
        function = tool.get(
            "function",
            {},
        )

        anthropic_tools.append(
            {
                "name": function["name"],
                "description": function.get(
                    "description",
                    "",
                ),
                "input_schema": function.get(
                    "parameters",
                    {
                        "type": "object",
                        "properties": {},
                    },
                ),
            }
        )

    request: dict = {
        "model": model or ANTHROPIC_DEFAULT_MODEL,
        "max_tokens": ANTHROPIC_MAX_TOKENS,
        "messages": anthropic_messages,
    }

    if anthropic_tools:
        request["tools"] = anthropic_tools

    return request


def _parse_final_message(response) -> AIResponse:
    tool_calls: list[ToolCall] = []
    text_parts: list[str] = []

    for block in response.content:
        if block.type == "text":
            text_parts.append(
                block.text
            )

        elif block.type == "tool_use":
            tool_calls.append(
                ToolCall(
                    id=block.id,
                    name=block.name,
                    arguments=block.input,
                )
            )

    return AIResponse(
        content="".join(text_parts),
        tool_calls=tool_calls,
    )


class AnthropicProvider(AIProvider):

    async def chat(
        self,
        messages: list[dict],
        model: str | None = None,
        api_key: str | None = None,
        tools: list[dict] | None = None,
    ) -> AIResponse:
        if not api_key:
            raise ValueError(
                "Anthropic API key is required"
            )

        client = AsyncAnthropic(api_key=api_key)

        try:
            response = await client.messages.create(
                **_build_request(messages, model, tools)
            )

            return _parse_final_message(response)

        except APIStatusError as error:
            raise _translate_status_error(error) from error

    async def stream_chat(
        self,
        messages: list[dict],
        model: str | None = None,
        api_key: str | None = None,
        tools: list[dict] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        if not api_key:
            raise ValueError(
                "Anthropic API key is required"
            )

        client = AsyncAnthropic(api_key=api_key)
        request = _build_request(messages, model, tools)

        try:
            async with client.messages.stream(
                **request
            ) as stream:
                async for text in stream.text_stream:
                    if text:
                        yield StreamText(text)

                final_message = await stream.get_final_message()

        except APIStatusError as error:
            raise _translate_status_error(error) from error

        yield StreamFinal(
            _parse_final_message(final_message)
        )

    async def get_models(
        self,
        api_key: str | None = None,
    ) -> list[dict]:
        if not api_key:
            raise ValueError(
                "Anthropic API key is required"
            )

        client = AsyncAnthropic(api_key=api_key)

        try:
            models = await client.models.list()

            return [
                {
                    "id": model.id,
                    "name": model.display_name or model.id,
                }
                for model in models.data
            ]

        except APIStatusError as error:
            if error.status_code in (401, 403):
                raise ValueError(
                    f"{ProviderErrorType.INVALID_API_KEY.value}: "
                    "Anthropic API key is invalid or unauthorized"
                )

            if error.status_code == 429:
                raise ValueError(
                    f"{ProviderErrorType.RATE_LIMIT.value}: "
                    "Anthropic rate limit or quota exceeded"
                )

            raise ValueError(
                f"{ProviderErrorType.UNKNOWN.value}: "
                "Failed to fetch Anthropic models"
            )
