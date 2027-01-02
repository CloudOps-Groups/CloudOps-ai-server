import asyncio
import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

import app.main as main
from app.main import app
from app.providers.base import (
    AIProvider,
    AIResponse,
    StreamFinal,
    StreamText,
    ToolCall,
    ToolCallAccumulator,
)
from app.tools.schema import ToolDefinition


def parse_sse(body: str) -> list[dict]:
    events: list[dict] = []

    for block in body.split("\n\n"):
        if not block.strip():
            continue

        data_lines = [
            line[len("data:"):].lstrip()
            for line in block.splitlines()
            if line.startswith("data:")
        ]

        if data_lines:
            events.append(json.loads("\n".join(data_lines)))

    return events


class ScriptedProvider(AIProvider):
    """Provider whose streamed events are scripted per round."""

    def __init__(self, rounds: list[list[object]]):
        self.rounds = rounds
        self.calls: list[dict] = []

    async def chat(self, messages, model=None, api_key=None, tools=None):
        raise AssertionError(
            "stream endpoint must call stream_chat, not chat"
        )

    async def stream_chat(
        self,
        messages,
        model=None,
        api_key=None,
        tools=None,
    ):
        self.calls.append(
            {
                "messages": [
                    dict(message) for message in messages
                ],
                "model": model,
                "api_key": api_key,
                "tools": tools,
            }
        )
        round_index = min(
            len(self.calls) - 1,
            len(self.rounds) - 1,
        )

        for item in self.rounds[round_index]:
            if isinstance(item, Exception):
                raise item

            yield item

    async def get_models(self, api_key=None):
        return []


@pytest.fixture
def client():
    return TestClient(app)


def patch_no_integrations(monkeypatch):
    monkeypatch.setattr(
        main,
        "get_user_integration_catalog",
        lambda tool_credentials: [],
    )

    async def no_integrations(**kwargs):
        return []

    monkeypatch.setattr(
        main,
        "select_integrations",
        no_integrations,
    )

    closed: list[list] = []

    async def close_user_tools(connections):
        closed.append(list(connections))

    monkeypatch.setattr(
        main,
        "close_user_tools",
        close_user_tools,
    )

    return closed


def test_sse_event_format():
    line = main._sse_event({"type": "token", "content": "hi"})

    assert line == 'data: {"type": "token", "content": "hi"}\n\n'


def test_build_user_content_parses_string_metadata():
    content = main._build_user_content(
        main.ChatRequest(
            userId="user-1",
            message="current question",
            context=[
                {
                    "content": "previous answer",
                    "metadata": '{"role":"assistant"}',
                },
                {
                    "content": "user fact",
                    "metadata": '{"role":"user"}',
                },
                {
                    "content": "plain context",
                    "metadata": "not-json",
                },
            ],
        )
    )

    assert "[ASSISTANT]\nprevious answer" in content
    assert "[USER]\nuser fact" in content
    assert "[CONTEXT]\nplain context" in content
    assert content.endswith(
        "Current user request:\n\ncurrent question"
    )


def test_tool_call_accumulator_reassembles_fragments():
    accumulator = ToolCallAccumulator()

    accumulator.add(0, "call_1", "search", '{"query":')
    accumulator.add(0, None, None, '"pods"}')
    accumulator.add(
        1,
        "call_2",
        "ping",
        "not-json",
    )
    accumulator.add(1, None, None, "")

    calls = accumulator.to_tool_calls()

    assert [
        (call.id, call.name, call.arguments)
        for call in calls
    ] == [
        ("call_1", "search", {"query": "pods"}),
        ("call_2", "ping", {}),
    ]


def test_default_stream_chat_falls_back_to_chat():
    class NonStreamingProvider(AIProvider):
        async def chat(
            self,
            messages,
            model=None,
            api_key=None,
            tools=None,
        ):
            return AIResponse(content="whole answer")

        async def get_models(self, api_key=None):
            return []

    async def collect():
        provider = NonStreamingProvider()
        events = []

        async for event in provider.stream_chat(
            messages=[
                {"role": "user", "content": "hi"}
            ]
        ):
            events.append(event)

        return events

    events = asyncio.run(collect())

    assert len(events) == 1
    assert isinstance(events[0], StreamFinal)
    assert events[0].response.content == "whole answer"


def test_stream_endpoint_emits_tokens_and_done(
    client,
    monkeypatch,
):
    provider = ScriptedProvider(
        [
            [
                StreamText("Hel"),
                StreamText("lo"),
                StreamFinal(AIResponse(content="Hello")),
            ]
        ]
    )

    monkeypatch.setattr(
        main,
        "get_provider",
        lambda name: provider,
    )
    closed = patch_no_integrations(monkeypatch)

    response = client.post(
        "/api/chat/stream",
        json={
            "userId": "user-1",
            "message": "hi",
            "provider": "openai",
            "model": "gpt-test",
            "api_key": "key",
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        "text/event-stream"
    )
    assert parse_sse(response.text) == [
        {"type": "token", "content": "Hel"},
        {"type": "token", "content": "lo"},
        {"type": "done", "response": "Hello"},
    ]
    assert closed == [[]]
    assert provider.calls[0]["tools"] is None


def test_stream_endpoint_runs_tools_and_streams_final_answer(
    client,
    monkeypatch,
):
    provider = ScriptedProvider(
        [
            [
                StreamFinal(
                    AIResponse(
                        content="",
                        tool_calls=[
                            ToolCall(
                                id="call-1",
                                name="list_issues",
                                arguments={"repo": "cloudops"},
                            )
                        ],
                    )
                )
            ],
            [
                StreamText("Done"),
                StreamFinal(AIResponse(content="Done")),
            ],
        ]
    )
    executions: list[tuple[dict, str]] = []

    async def execute(arguments, user_id):
        executions.append((arguments, user_id))
        return {"issues": []}

    tool = ToolDefinition(
        id="github:list_issues",
        provider_id="github",
        source="custom",
        model_definition={
            "type": "function",
            "function": {
                "name": "list_issues",
                "description": "List issues",
                "parameters": {"type": "object"},
            },
        },
        execute=execute,
    )

    monkeypatch.setattr(
        main,
        "get_provider",
        lambda name: provider,
    )
    monkeypatch.setattr(
        main,
        "get_user_integration_catalog",
        lambda tool_credentials: [
            {
                "provider_id": "github",
                "name": "GitHub",
            }
        ],
    )

    async def select_integrations(**kwargs):
        return ["github"]

    async def build_tools(**kwargs):
        return [tool], ["connection-1"]

    async def select_tools(**kwargs):
        return ["github:list_issues"]

    closed: list[list] = []

    async def close_user_tools(connections):
        closed.append(list(connections))

    monkeypatch.setattr(
        main,
        "select_integrations",
        select_integrations,
    )
    monkeypatch.setattr(
        main,
        "build_selected_integration_tools",
        build_tools,
    )
    monkeypatch.setattr(main, "select_tools", select_tools)
    monkeypatch.setattr(
        main,
        "close_user_tools",
        close_user_tools,
    )

    response = client.post(
        "/api/chat/stream",
        json={
            "userId": "user-1",
            "message": "list github issues",
            "provider": "openai",
            "model": "gpt-test",
            "api_key": "key",
        },
    )

    assert response.status_code == 200
    assert parse_sse(response.text) == [
        {
            "type": "tool_start",
            "id": "call-1",
            "name": "list_issues",
        },
        {
            "type": "tool_result",
            "id": "call-1",
            "name": "list_issues",
            "ok": True,
        },
        {"type": "token", "content": "Done"},
        {"type": "done", "response": "Done"},
    ]
    assert executions == [({"repo": "cloudops"}, "user-1")]
    assert closed == [["connection-1"]]
    assert len(provider.calls) == 2
    assert provider.calls[0]["tools"]
    second_round_messages = provider.calls[1]["messages"]
    assert second_round_messages[-2]["tool_calls"][0]["id"] == "call-1"
    assert second_round_messages[-1]["role"] == "tool"
    assert json.loads(second_round_messages[-1]["content"]) == {
        "issues": []
    }


def test_stream_endpoint_reports_mid_stream_error(
    client,
    monkeypatch,
):
    provider = ScriptedProvider(
        [
            [
                StreamText("partial"),
                ValueError("rate_limit: slow down"),
            ]
        ]
    )

    monkeypatch.setattr(
        main,
        "get_provider",
        lambda name: provider,
    )
    closed = patch_no_integrations(monkeypatch)

    response = client.post(
        "/api/chat/stream",
        json={
            "userId": "user-1",
            "message": "hi",
            "provider": "openai",
            "api_key": "key",
        },
    )

    assert response.status_code == 200
    assert parse_sse(response.text) == [
        {"type": "token", "content": "partial"},
        {"type": "error", "message": "rate_limit: slow down"},
    ]
    assert closed == [[]]


def test_stream_endpoint_rejects_unsupported_provider(client):
    response = client.post(
        "/api/chat/stream",
        json={
            "userId": "user-1",
            "message": "hi",
            "provider": "does-not-exist",
        },
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "Unsupported AI provider: does-not-exist"
    }


def test_stream_endpoint_reports_failed_tool_execution(
    client,
    monkeypatch,
):
    provider = ScriptedProvider(
        [
            [
                StreamFinal(
                    AIResponse(
                        tool_calls=[
                            ToolCall(
                                id="call-1",
                                name="broken",
                                arguments={},
                            )
                        ]
                    )
                )
            ],
            [
                StreamText("Tool failed. "),
                StreamFinal(AIResponse(content="Tool failed.")),
            ],
        ]
    )

    async def failing_execute(arguments, user_id):
        raise RuntimeError("tool exploded")

    tool = ToolDefinition(
        id="github:broken",
        provider_id="github",
        source="custom",
        model_definition={
            "type": "function",
            "function": {
                "name": "broken",
                "description": "Broken",
                "parameters": {"type": "object"},
            },
        },
        execute=failing_execute,
    )

    monkeypatch.setattr(
        main,
        "get_provider",
        lambda name: provider,
    )
    monkeypatch.setattr(
        main,
        "get_user_integration_catalog",
        lambda tool_credentials: [
            {"provider_id": "github", "name": "GitHub"}
        ],
    )

    async def select_integrations(**kwargs):
        return ["github"]

    async def build_tools(**kwargs):
        return [tool], ["connection-1"]

    async def select_tools(**kwargs):
        return ["github:broken"]

    closed: list[list] = []

    async def close_user_tools(connections):
        closed.append(list(connections))

    monkeypatch.setattr(
        main,
        "select_integrations",
        select_integrations,
    )
    monkeypatch.setattr(
        main,
        "build_selected_integration_tools",
        build_tools,
    )
    monkeypatch.setattr(main, "select_tools", select_tools)
    monkeypatch.setattr(
        main,
        "close_user_tools",
        close_user_tools,
    )

    response = client.post(
        "/api/chat/stream",
        json={
            "userId": "user-1",
            "message": "use github",
            "provider": "openai",
            "api_key": "key",
        },
    )

    assert response.status_code == 200
    assert parse_sse(response.text) == [
        {
            "type": "tool_start",
            "id": "call-1",
            "name": "broken",
        },
        {
            "type": "tool_result",
            "id": "call-1",
            "name": "broken",
            "ok": False,
            "error": "tool exploded",
        },
        {
            "type": "token",
            "content": "Tool failed. ",
        },
        {
            "type": "done",
            "response": "Tool failed.",
        },
    ]
    assert closed == [["connection-1"]]


def test_openai_provider_streams_text_and_tool_call_fragments(
    monkeypatch,
):
    def chunk(content=None, tool_calls=None):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=content,
                        tool_calls=tool_calls,
                    )
                )
            ]
        )

    chunks = [
        chunk(content="Hi "),
        chunk(
            tool_calls=[
                SimpleNamespace(
                    index=0,
                    id="call_abc",
                    function=SimpleNamespace(
                        name="list_issues",
                        arguments='{"repo"',
                    ),
                )
            ]
        ),
        chunk(content="there"),
        chunk(
            tool_calls=[
                SimpleNamespace(
                    index=0,
                    id=None,
                    function=SimpleNamespace(
                        name=None,
                        arguments=':"cloudops"}',
                    ),
                )
            ]
        ),
    ]
    captured: dict = {}

    class FakeStream:
        def __init__(self, items):
            self._iterator = iter(items)

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self._iterator)
            except StopIteration as error:
                raise StopAsyncIteration from error

    class FakeOpenAI:
        def __init__(self, api_key=None):
            captured["api_key"] = api_key
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=self._create
                )
            )

        async def _create(self, **kwargs):
            captured["request"] = kwargs
            return FakeStream(chunks)

    monkeypatch.setattr(
        "app.providers.openai.AsyncOpenAI",
        FakeOpenAI,
    )
    from app.providers.openai import OpenAIProvider

    async def collect():
        provider = OpenAIProvider()
        events = []

        async for event in provider.stream_chat(
            messages=[
                {"role": "user", "content": "list issues"}
            ],
            model="gpt-test",
            api_key="secret",
            tools=[
                {
                    "type": "function",
                    "function": {"name": "list_issues"},
                }
            ],
        ):
            events.append(event)

        return events

    events = asyncio.run(collect())

    assert [event.text for event in events[:-1]] == ["Hi ", "there"]
    final = events[-1]
    assert isinstance(final, StreamFinal)
    assert final.response.content == "Hi there"
    assert len(final.response.tool_calls) == 1
    tool_call = final.response.tool_calls[0]
    assert tool_call.id == "call_abc"
    assert tool_call.name == "list_issues"
    assert tool_call.arguments == {"repo": "cloudops"}
    assert captured["api_key"] == "secret"
    assert captured["request"]["stream"] is True
    assert captured["request"]["model"] == "gpt-test"
    assert captured["request"]["tools"]


def test_provider_registry_exposes_openrouter():
    from app.providers import (
        get_provider,
        get_provider_metadata,
    )
    from app.providers.openrouter import OpenRouterProvider

    assert isinstance(
        get_provider("openrouter"),
        OpenRouterProvider,
    )
    metadata = {
        provider["id"]: provider
        for provider in get_provider_metadata()
    }
    assert metadata["openrouter"] == {
        "id": "openrouter",
        "name": "OpenRouter",
        "requires_api_key": True,
    }


def test_openrouter_provider_uses_openrouter_endpoint_and_streams(
    monkeypatch,
):
    from app.providers.openrouter import OpenRouterProvider

    def chunk(content=None):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=content,
                        tool_calls=None,
                    )
                )
            ]
        )

    class FakeStream:
        def __init__(self, items):
            self._iterator = iter(items)

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self._iterator)
            except StopIteration as error:
                raise StopAsyncIteration from error

    captured: dict = {}

    class FakeOpenAI:
        def __init__(self, api_key=None, base_url=None):
            captured["api_key"] = api_key
            captured["base_url"] = base_url
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=self._create
                )
            )

        async def _create(self, **kwargs):
            captured["request"] = kwargs
            return FakeStream(
                [chunk(content="Hel"), chunk(content="lo")]
            )

    monkeypatch.setattr(
        "app.providers.openai.AsyncOpenAI",
        FakeOpenAI,
    )

    async def collect():
        provider = OpenRouterProvider()
        events = []

        async for event in provider.stream_chat(
            messages=[
                {"role": "user", "content": "hi"}
            ],
            api_key="sk-or-test",
        ):
            events.append(event)

        return events

    events = asyncio.run(collect())

    assert captured["api_key"] == "sk-or-test"
    assert captured["base_url"] == "https://openrouter.ai/api/v1"
    assert captured["request"]["model"] == "openai/gpt-4o-mini"
    assert captured["request"]["stream"] is True
    assert [event.text for event in events[:-1]] == ["Hel", "lo"]
    final = events[-1]
    assert isinstance(final, StreamFinal)
    assert final.response.content == "Hello"


def test_openrouter_provider_lists_text_models_only(monkeypatch):
    from app.providers.openrouter import OpenRouterProvider

    captured: dict = {}

    class FakeOpenAI:
        def __init__(self, api_key=None, base_url=None):
            captured["base_url"] = base_url
            self.models = SimpleNamespace(list=self._list)

        async def _list(self):
            return SimpleNamespace(
                data=[
                    SimpleNamespace(
                        id="openai/gpt-4o-mini",
                        name="OpenAI: GPT-4o mini",
                        architecture={
                            "output_modalities": ["text"]
                        },
                    ),
                    SimpleNamespace(
                        id="black-forest-labs/flux",
                        name="FLUX",
                        architecture={
                            "output_modalities": ["image"]
                        },
                    ),
                    SimpleNamespace(
                        id="plain/model",
                        name=None,
                        architecture=None,
                    ),
                ]
            )

    monkeypatch.setattr(
        "app.providers.openai.AsyncOpenAI",
        FakeOpenAI,
    )

    async def collect():
        return await OpenRouterProvider().get_models(
            api_key="sk-or-test"
        )

    models = asyncio.run(collect())

    assert captured["base_url"] == "https://openrouter.ai/api/v1"
    assert models == [
        {
            "id": "openai/gpt-4o-mini",
            "name": "OpenAI: GPT-4o mini",
        },
        {
            "id": "plain/model",
            "name": "plain/model",
        },
    ]


def test_anthropic_provider_streams_text_and_tool_use(monkeypatch):
    from app.providers.anthropic import AnthropicProvider

    captured: dict = {}

    class FakeMessageStream:
        def __init__(self):
            async def text_stream():
                yield "Hel"
                yield "lo"

            self.text_stream = text_stream()

        async def get_final_message(self):
            return SimpleNamespace(
                content=[
                    SimpleNamespace(type="text", text="Hello"),
                    SimpleNamespace(
                        type="tool_use",
                        id="toolu_1",
                        name="search",
                        input={"q": "pods"},
                    ),
                ]
            )

    class FakeStreamManager:
        async def __aenter__(self):
            return FakeMessageStream()

        async def __aexit__(self, *args):
            return False

    class FakeAnthropic:
        def __init__(self, api_key=None):
            captured["api_key"] = api_key
            self.messages = self

        def stream(self, **kwargs):
            captured["request"] = kwargs
            return FakeStreamManager()

    monkeypatch.setattr(
        "app.providers.anthropic.AsyncAnthropic",
        FakeAnthropic,
    )

    async def collect():
        provider = AnthropicProvider()
        events = []

        async for event in provider.stream_chat(
            messages=[
                {"role": "user", "content": "check pods"}
            ],
            model="claude-test",
            api_key="secret",
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "search",
                        "description": "Search",
                        "parameters": {"type": "object"},
                    },
                }
            ],
        ):
            events.append(event)

        return events

    events = asyncio.run(collect())

    assert [event.text for event in events[:-1]] == ["Hel", "lo"]
    final = events[-1]
    assert isinstance(final, StreamFinal)
    assert final.response.content == "Hello"
    assert final.response.tool_calls == [
        ToolCall(
            id="toolu_1",
            name="search",
            arguments={"q": "pods"},
        )
    ]
    assert captured["api_key"] == "secret"
    assert captured["request"]["model"] == "claude-test"
    assert captured["request"]["tools"][0]["name"] == "search"


def test_gemini_provider_streams_text_and_function_calls(
    monkeypatch,
):
    from app.providers.gemini import GeminiProvider

    class FakeGeminiModels:
        async def generate_content_stream(self, **kwargs):
            async def generate():
                yield SimpleNamespace(
                    candidates=[
                        SimpleNamespace(
                            content=SimpleNamespace(
                                parts=[
                                    SimpleNamespace(
                                        text="Hel",
                                        function_call=None,
                                    )
                                ]
                            )
                        )
                    ]
                )
                yield SimpleNamespace(
                    candidates=[
                        SimpleNamespace(
                            content=SimpleNamespace(
                                parts=[
                                    SimpleNamespace(
                                        text="lo",
                                        function_call=None,
                                    ),
                                    SimpleNamespace(
                                        text=None,
                                        function_call=SimpleNamespace(
                                            name="search",
                                            args={"q": "pods"},
                                        ),
                                        thought_signature=b"sig",
                                    ),
                                ]
                            )
                        )
                    ]
                )

            return generate()

    class FakeClient:
        def __init__(self, api_key=None):
            self.aio = SimpleNamespace(
                models=FakeGeminiModels()
            )

    monkeypatch.setattr(
        "app.providers.gemini.genai.Client",
        FakeClient,
    )

    async def collect():
        provider = GeminiProvider()
        events = []

        async for event in provider.stream_chat(
            messages=[
                {"role": "user", "content": "check pods"}
            ],
            model="gemini-test",
            api_key="secret",
        ):
            events.append(event)

        return events

    events = asyncio.run(collect())

    assert [event.text for event in events[:-1]] == ["Hel", "lo"]
    final = events[-1]
    assert isinstance(final, StreamFinal)
    assert final.response.content == "Hello"
    assert len(final.response.tool_calls) == 1
    tool_call = final.response.tool_calls[0]
    assert tool_call.id == "gemini-call-0"
    assert tool_call.name == "search"
    assert tool_call.arguments == {"q": "pods"}
    assert tool_call.metadata == {"thought_signature": b"sig"}


def test_gemini_provider_lists_chat_models_sorted(monkeypatch):
    from app.providers import gemini as gemini_module
    from app.providers.gemini import GeminiProvider

    entries = [
        (
            "gemini-2.5-flash-preview-tts",
            "Gemini 2.5 Flash TTS",
            ["generateContent", "countTokens"],
        ),
        (
            "gemma-4-26b-a4b-it",
            "Gemma 4 26B",
            ["generateContent", "countTokens"],
        ),
        (
            "gemini-2.5-flash",
            "Gemini 2.5 Flash",
            ["generateContent", "countTokens"],
        ),
        (
            "gemini-flash-latest",
            "Gemini Flash Latest",
            ["generateContent", "countTokens"],
        ),
        (
            "gemini-3.5-flash-lite",
            "Gemini 3.5 Flash Lite",
            ["generateContent", "countTokens"],
        ),
        (
            "gemini-3.8-flash-tts",
            "Gemini 3.8 Flash TTS",
            ["generateContent", "countTokens"],
        ),
        (
            "gemini-3.1-flash-image",
            "Nano Banana 2",
            ["generateContent", "countTokens"],
        ),
        (
            "nano-banana-pro-preview",
            "Nano Banana Pro",
            ["generateContent", "countTokens"],
        ),
        (
            "gemini-3.8-live",
            "Gemini 3.8 Live",
            ["bidiGenerateContent"],
        ),
        (
            "gemini-embedding-2",
            "Gemini Embedding 2",
            ["embedContent", "countTokens"],
        ),
        (
            "lyria-4",
            "Lyria 4",
            ["generateContent", "countTokens"],
        ),
        (
            "gemini-3.5-flash",
            "Gemini 3.5 Flash",
            ["generateContent", "countTokens"],
        ),
        (
            "gemini-3.1-pro-preview",
            "Gemini 3.1 Pro Preview",
            ["generateContent", "countTokens"],
        ),
    ]

    class FakeGeminiModels:
        async def list(self):
            async def generate():
                for name, display_name, actions in entries:
                    yield SimpleNamespace(
                        name=f"models/{name}",
                        display_name=display_name,
                        supported_actions=actions,
                    )

            return generate()

    class FakeClient:
        def __init__(self, api_key=None):
            self.aio = SimpleNamespace(
                models=FakeGeminiModels()
            )

    monkeypatch.setattr(
        gemini_module.genai,
        "Client",
        FakeClient,
    )

    async def collect():
        return await GeminiProvider().get_models(
            api_key="secret"
        )

    models = asyncio.run(collect())

    assert models == [
        {
            "id": "gemini-3.5-flash-lite",
            "name": "Gemini 3.5 Flash Lite",
        },
        {
            "id": "gemini-flash-latest",
            "name": "Gemini Flash Latest",
        },
        {
            "id": "gemini-3.5-flash",
            "name": "Gemini 3.5 Flash",
        },
        {
            "id": "gemini-3.1-pro-preview",
            "name": "Gemini 3.1 Pro Preview",
        },
        {
            "id": "gemma-4-26b-a4b-it",
            "name": "Gemma 4 26B",
        },
    ]


def test_gemini_model_not_found_includes_provider_detail():
    from app.providers.gemini import _translate_chat_error

    class FakeAPIError(Exception):
        code = 404
        message = (
            '{\n  "error": {\n    "code": 404,\n'
            '    "message": "This model is no longer available '
            'to new users.",\n'
            '    "status": "NOT_FOUND"\n  }\n}'
        )

    error = _translate_chat_error(FakeAPIError())

    assert str(error).startswith("model_not_found: ")
    assert "This model is no longer available to new users." in str(error)
    assert '"status"' not in str(error)


def test_gemini_unavailable_maps_to_provider_unavailable():
    from app.providers.gemini import _translate_chat_error

    class FakeAPIError(Exception):
        code = 503
        message = "This model is currently experiencing high demand."

    error = _translate_chat_error(FakeAPIError())

    assert str(error).startswith("provider_unavailable: ")


def test_ollama_provider_streams_json_lines(monkeypatch):
    from app.providers import ollama as ollama_module
    from app.providers.ollama import OllamaProvider

    captured: dict = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        async def aiter_lines(self):
            yield json.dumps(
                {
                    "message": {"content": "Hel"},
                    "done": False,
                }
            )
            yield json.dumps(
                {
                    "message": {"content": "lo"},
                    "done": False,
                }
            )
            yield json.dumps(
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "search",
                                    "arguments": {
                                        "q": "pods"
                                    },
                                }
                            }
                        ],
                    },
                    "done": False,
                }
            )
            yield json.dumps({"done": True})

    class FakeStreamContext:
        async def __aenter__(self):
            return FakeResponse()

        async def __aexit__(self, *args):
            return False

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method, url, json=None):
            captured["method"] = method
            captured["url"] = url
            captured["payload"] = json
            return FakeStreamContext()

    monkeypatch.setattr(
        ollama_module.httpx,
        "AsyncClient",
        FakeAsyncClient,
    )

    async def collect():
        provider = OllamaProvider()
        events = []

        async for event in provider.stream_chat(
            messages=[
                {"role": "user", "content": "check pods"}
            ],
            model="qwen3",
            api_key="https://ollama.example.com",
        ):
            events.append(event)

        return events

    events = asyncio.run(collect())

    assert [event.text for event in events[:-1]] == ["Hel", "lo"]
    final = events[-1]
    assert isinstance(final, StreamFinal)
    assert final.response.content == "Hello"
    assert final.response.tool_calls == [
        ToolCall(
            id="ollama-call-0",
            name="search",
            arguments={"q": "pods"},
        )
    ]
    assert captured["method"] == "POST"
    assert captured["url"] == (
        "https://ollama.example.com/api/chat"
    )
    assert captured["payload"]["stream"] is True
