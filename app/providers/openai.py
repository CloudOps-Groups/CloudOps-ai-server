from collections.abc import AsyncIterator
import json

from openai import AsyncOpenAI, APIStatusError

from app.config import OPENAI_DEFAULT_MODEL
from .base import (
    AIProvider,
    AIResponse,
    ProviderErrorType,
    StreamEvent,
    StreamFinal,
    StreamText,
    ToolCall,
    ToolCallAccumulator,
)


def _translate_status_error(
    error: APIStatusError,
    provider_name: str = "OpenAI",
    *,
    models: bool = False,
) -> ValueError:
    if error.status_code in (401, 403):
        return ValueError(
            f"{ProviderErrorType.INVALID_API_KEY.value}: "
            f"{provider_name} API key is invalid or unauthorized"
        )

    if error.status_code == 429:
        return ValueError(
            f"{ProviderErrorType.RATE_LIMIT.value}: "
            f"{provider_name} rate limit or quota exceeded"
        )

    if models:
        return ValueError(
            f"{ProviderErrorType.UNKNOWN.value}: "
            f"Failed to fetch {provider_name} models"
        )

    if error.status_code == 404:
        return ValueError(
            f"{ProviderErrorType.MODEL_NOT_FOUND.value}: "
            f"The selected {provider_name} model was not found or is unavailable"
        )

    detail = ""
    try:
        body = getattr(error, "body", None)
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                detail = str(err.get("message") or err.get("code") or "")
            elif err:
                detail = str(err)
        elif body:
            detail = str(body)
    except Exception:
        detail = ""

    suffix = f": {detail}" if detail else ""
    return ValueError(
        f"{ProviderErrorType.UNKNOWN.value}: "
        f"{provider_name} request failed (status {error.status_code}){suffix}"
    )


def _parse_tool_calls(message_tool_calls) -> list[ToolCall]:
    tool_calls: list[ToolCall] = []

    for call in message_tool_calls or []:
        try:
            arguments = json.loads(
                call.function.arguments
            )
        except json.JSONDecodeError:
            arguments = {}

        tool_calls.append(
            ToolCall(
                id=call.id,
                name=call.function.name,
                arguments=arguments,
            )
        )

    return tool_calls


class OpenAIProvider(AIProvider):
    provider_id = "openai"
    display_name = "OpenAI"
    default_model = OPENAI_DEFAULT_MODEL
    base_url: str | None = None

    def _create_client(self, api_key: str) -> AsyncOpenAI:
        if self.base_url:
            return AsyncOpenAI(
                api_key=api_key,
                base_url=self.base_url,
            )

        return AsyncOpenAI(api_key=api_key)

    def _status_error(self, error: APIStatusError) -> ValueError:
        return _translate_status_error(
            error,
            self.display_name,
        )

    def _models_error(self, error: APIStatusError) -> ValueError:
        return _translate_status_error(
            error,
            self.display_name,
            models=True,
        )

    async def chat(
        self,
        messages: list[dict],
        model: str | None = None,
        api_key: str | None = None,
        tools: list[dict] | None = None,
    ) -> AIResponse:
        if not api_key:
            raise ValueError(
                f"{self.display_name} API key is required"
            )

        client = self._create_client(api_key)

        try:
            request: dict = {
                "model": model or self.default_model,
                "messages": messages,
            }

            if tools:
                request["tools"] = tools

            response = await client.chat.completions.create(
                **request
            )

            message = response.choices[0].message

            return AIResponse(
                content=message.content or "",
                tool_calls=_parse_tool_calls(message.tool_calls),
            )

        except APIStatusError as error:
            raise self._status_error(error) from error

    async def stream_chat(
        self,
        messages: list[dict],
        model: str | None = None,
        api_key: str | None = None,
        tools: list[dict] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        if not api_key:
            raise ValueError(
                f"{self.display_name} API key is required"
            )

        client = self._create_client(api_key)
        request: dict = {
            "model": model or self.default_model,
            "messages": messages,
            "stream": True,
        }

        if tools:
            request["tools"] = tools

        content_parts: list[str] = []
        tool_calls = ToolCallAccumulator()

        try:
            stream = await client.chat.completions.create(
                **request
            )

            async for chunk in stream:
                choices = chunk.choices or []

                if not choices:
                    continue

                delta = choices[0].delta

                if delta is None:
                    continue

                if delta.content:
                    content_parts.append(delta.content)
                    yield StreamText(delta.content)

                for call in delta.tool_calls or []:
                    function = call.function

                    tool_calls.add(
                        index=getattr(call, "index", 0) or 0,
                        call_id=getattr(call, "id", None),
                        name=(
                            function.name
                            if function is not None
                            else None
                        ),
                        arguments=(
                            function.arguments
                            if function is not None
                            else None
                        ),
                    )

        except APIStatusError as error:
            raise self._status_error(error) from error

        yield StreamFinal(
            AIResponse(
                content="".join(content_parts),
                tool_calls=tool_calls.to_tool_calls(
                    id_prefix=f"{self.provider_id}-call"
                ),
            )
        )

    async def get_models(
        self,
        api_key: str | None = None,
    ) -> list[dict]:
        if not api_key:
            raise ValueError(
                f"{self.display_name} API key is required"
            )

        client = self._create_client(api_key)

        try:
            models = await client.models.list()

            return [
                {
                    "id": model.id,
                    "name": model.id,
                }
                for model in models.data
            ]

        except APIStatusError as error:
            raise self._models_error(error) from error
