from collections.abc import AsyncIterator
import json
import re

from google import genai
from google.genai import types

from app.config import GEMINI_DEFAULT_MODEL
from .base import (
    AIProvider,
    AIResponse,
    ProviderErrorType,
    StreamEvent,
    StreamFinal,
    StreamText,
    ToolCall,
)


_NON_TEXT_MODEL_MARKERS = (
    "tts",
    "embedding",
    "imagen",
    "veo",
    "image",
    "audio",
    "live",
    "lyria",
    "transcribe",
    "robotics",
    "computer-use",
    "deep-research",
    "antigravity",
    "nano-banana",
    "aqa",
    "genie",
    "decision",
)

# These generations are still returned by the models endpoint but are
# rejected with 404 for newly created API keys.
_LEGACY_GEMINI_MODEL_PREFIXES = (
    "gemini-1.0",
    "gemini-1.5",
    "gemini-2.0",
    "gemini-2.5",
)

_PREFERRED_GEMINI_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemini-3.5-flash",
    "gemini-pro-latest",
)


def _is_text_model(
    model_id: str,
    supported_actions: list[str] | None = None,
) -> bool:
    if (
        supported_actions is not None
        and "generateContent" not in supported_actions
    ):
        return False

    normalized = model_id.lower()

    if normalized.startswith(_LEGACY_GEMINI_MODEL_PREFIXES):
        return False

    return not any(
        marker in normalized
        for marker in _NON_TEXT_MODEL_MARKERS
    )


def _model_priority(model_id: str) -> int:
    normalized = model_id.lower()

    if normalized in _PREFERRED_GEMINI_MODELS:
        return _PREFERRED_GEMINI_MODELS.index(normalized)

    if normalized.startswith("gemini-"):
        return len(_PREFERRED_GEMINI_MODELS)

    return len(_PREFERRED_GEMINI_MODELS) + 1


def _build_contents(messages: list[dict]) -> list[dict]:
    contents: list[dict] = []

    for message in messages:
        role = message["role"]

        if role == "user":
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": message.get(
                                "content",
                                "",
                            )
                        }
                    ],
                }
            )

        elif role == "assistant":
            parts: list[dict] = []

            if message.get("content"):
                parts.append(
                    {
                        "text": message["content"]
                    }
                )

            for call in message.get(
                "tool_calls",
                [],
            ):
                function_call = {
                    "name": call[
                        "function"
                    ]["name"],
                    "args": json.loads(
                        call[
                            "function"
                        ]["arguments"]
                    ),
                }

                thought_signature = call.get("metadata", {}).get("thought_signature")

                part = {"function_call": function_call}

                if thought_signature:
                    part["thought_signature"] = thought_signature

                parts.append(part)

            contents.append(
                {
                    "role": "model",
                    "parts": parts,
                }
            )

        elif role == "tool":
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "function_response": {
                                "name": message[
                                    "name"
                                ],
                                "response": {
                                    "result": json.loads(
                                        message[
                                            "content"
                                        ]
                                    )
                                },
                            }
                        }
                    ],
                }
            )

    return contents


def _build_config(
    tools: list[dict] | None,
) -> types.GenerateContentConfig | None:
    declarations: list[
        types.FunctionDeclaration
    ] = []

    for tool in tools or []:
        function = tool.get(
            "function",
            {},
        )

        declarations.append(
            types.FunctionDeclaration(
                name=function["name"],
                description=function.get(
                    "description",
                    "",
                ),
                parameters_json_schema=function.get(
                    "parameters",
                    {
                        "type": "object",
                        "properties": {},
                    },
                ),
            )
        )

    if not declarations:
        return None

    return types.GenerateContentConfig(
        tools=[
            types.Tool(
                function_declarations=declarations
            )
        ]
    )


def _extract_error_detail(detail: str) -> str:
    match = re.search(
        r'"message"\s*:\s*"((?:[^"\\]|\\.)*)"',
        detail,
    )

    if match:
        try:
            return json.loads(f'"{match.group(1)}"')
        except json.JSONDecodeError:
            return match.group(1)

    return detail


def _translate_chat_error(error: Exception) -> ValueError:
    code = getattr(error, "code", None)
    detail = getattr(error, "message", None)

    if not isinstance(detail, str) or not detail.strip():
        detail = None
    else:
        detail = _extract_error_detail(detail)

    error_message = str(error).lower()
    status_message = (
        f"{code or ''} {detail or ''} {error_message}"
    ).lower()

    if (
        code == 401
        or "401" in status_message
        or "unauthorized" in status_message
        or "api key not valid" in status_message
    ):
        return ValueError(
            f"{ProviderErrorType.INVALID_API_KEY.value}: "
            "Gemini API key is invalid or unauthorized"
        )

    if (
        code == 403
        or "403" in status_message
        or "permission" in status_message
    ):
        return ValueError(
            f"{ProviderErrorType.ACCESS_DENIED.value}: "
            "Access to the Gemini model was denied"
        )

    if (
        code == 429
        or "429" in status_message
        or "quota" in status_message
        or "rate limit" in status_message
    ):
        return ValueError(
            f"{ProviderErrorType.RATE_LIMIT.value}: "
            "Gemini rate limit or quota exceeded"
        )

    if (
        code == 404
        or "404" in status_message
        or "not found" in status_message
    ):
        message = (
            f"{ProviderErrorType.MODEL_NOT_FOUND.value}: "
            "The selected Gemini model was not found or is unavailable"
        )

        if detail:
            message = f"{message}. {detail}"

        return ValueError(message)

    if code == 503 or "503" in status_message:
        return ValueError(
            f"{ProviderErrorType.PROVIDER_UNAVAILABLE.value}: "
            "Gemini is temporarily unavailable. Please try again."
        )

    print(
        "Gemini API error:",
        repr(error),
    )

    return ValueError(
        f"{ProviderErrorType.UNKNOWN.value}: "
        f"Gemini request failed: {detail or error}"
    )


def _tool_call_from_part(
    part,
    index: int,
) -> ToolCall | None:
    function_call = getattr(
        part,
        "function_call",
        None,
    )

    if not function_call:
        return None

    metadata: dict = {}

    thought_signature = getattr(
        part,
        "thought_signature",
        None,
    )

    if thought_signature:
        metadata["thought_signature"] = thought_signature

    return ToolCall(
        id=f"gemini-call-{index}",
        name=function_call.name,
        arguments=dict(function_call.args),
        metadata=metadata,
    )


class GeminiProvider(AIProvider):

    async def chat(
        self,
        messages: list[dict],
        model: str | None = None,
        api_key: str | None = None,
        tools: list[dict] | None = None,
    ) -> AIResponse:
        if not api_key:
            raise ValueError(
                "Gemini API key is required"
            )

        client = genai.Client(
            api_key=api_key
        )

        contents = _build_contents(messages)
        config = _build_config(tools)

        try:
            response = await client.aio.models.generate_content(
                model=model or GEMINI_DEFAULT_MODEL,
                contents=contents,
                config=config,
            )

            tool_calls: list[ToolCall] = []
            text_parts: list[str] = []

            candidate = (
                response.candidates[0]
                if response.candidates
                else None
            )

            if candidate:
                for part in candidate.content.parts:

                    if getattr(
                        part,
                        "text",
                        None,
                    ):
                        text_parts.append(
                            part.text
                        )

                    tool_call = _tool_call_from_part(
                        part,
                        len(tool_calls),
                    )

                    if tool_call:
                        tool_calls.append(tool_call)

            return AIResponse(
                content="".join(text_parts),
                tool_calls=tool_calls,
            )

        except Exception as error:
            raise _translate_chat_error(error) from error

    async def stream_chat(
        self,
        messages: list[dict],
        model: str | None = None,
        api_key: str | None = None,
        tools: list[dict] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        if not api_key:
            raise ValueError(
                "Gemini API key is required"
            )

        client = genai.Client(
            api_key=api_key
        )

        contents = _build_contents(messages)
        config = _build_config(tools)
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        try:
            stream = await client.aio.models.generate_content_stream(
                model=model or GEMINI_DEFAULT_MODEL,
                contents=contents,
                config=config,
            )

            async for chunk in stream:
                candidates = (
                    getattr(chunk, "candidates", None)
                    or []
                )

                for candidate in candidates:
                    content = getattr(
                        candidate,
                        "content",
                        None,
                    )
                    parts = (
                        getattr(content, "parts", None)
                        or []
                    )

                    for part in parts:
                        text = getattr(part, "text", None)

                        if text:
                            text_parts.append(text)
                            yield StreamText(text)

                        tool_call = _tool_call_from_part(
                            part,
                            len(tool_calls),
                        )

                        if tool_call:
                            tool_calls.append(tool_call)

        except Exception as error:
            raise _translate_chat_error(error) from error

        yield StreamFinal(
            AIResponse(
                content="".join(text_parts),
                tool_calls=tool_calls,
            )
        )

    async def get_models(
        self,
        api_key: str | None = None,
    ) -> list[dict]:
        if not api_key:
            raise ValueError(
                "Gemini API key is required"
            )

        client = genai.Client(
            api_key=api_key
        )

        try:
            models = []

            async for model in await client.aio.models.list():
                if model.name:
                    model_id = model.name.split(
                        "/"
                    )[-1]

                    supported_actions = getattr(
                        model,
                        "supported_actions",
                        None,
                    )

                    if not _is_text_model(
                        model_id,
                        supported_actions,
                    ):
                        continue

                    models.append(
                        {
                            "id": model_id,
                            "name": (
                                model.display_name
                                or model_id
                            ),
                        }
                    )

            models.sort(
                key=lambda item: _model_priority(
                    item["id"]
                )
            )

            return models

        except Exception as error:
            error_message = str(error).lower()

            if (
                "401" in error_message
                or "unauthorized" in error_message
            ):
                raise ValueError(
                    f"{ProviderErrorType.INVALID_API_KEY.value}: "
                    "Gemini API key is invalid or unauthorized"
                )

            if (
                "403" in error_message
                or "permission" in error_message
            ):
                raise ValueError(
                    f"{ProviderErrorType.ACCESS_DENIED.value}: "
                    "Access to Gemini models was denied"
                )

            if (
                "429" in error_message
                or "quota" in error_message
            ):
                raise ValueError(
                    f"{ProviderErrorType.RATE_LIMIT.value}: "
                    "Gemini rate limit or quota exceeded"
                )

            raise ValueError(
                f"{ProviderErrorType.UNKNOWN.value}: "
                "Failed to fetch Gemini models"
            )
