# CloudOps AI Server

Stateless FastAPI microservice that handles LLM orchestration, model discovery, embedding generation, and dynamic MCP tool execution for the CloudOps platform.

---

## 1. Project Overview

**CloudOps AI Server** is the Python-based AI execution layer of the CloudOps platform. It receives normalized requests from the CloudOps backend, invokes the user's chosen LLM provider, discovers and executes relevant DevOps tools over the Model Context Protocol (MCP), and returns the final generated response.

This service exists as a standalone microservice to isolate Python AI/MCP logics, multi-provider request translation, and long-running tool-calling loops from the Node.js API backend and the Next.js frontend.

### Primary Responsibilities

- **Multi-provider LLM abstraction**: Unified chat, text generation, and model discovery interfaces across Ollama, OpenAI, OpenRouter, Anthropic, Google Gemini, and Groq.
- **Dynamic MCP tool orchestration**: Discovers connected DevOps integrations, selects only the integrations and tools needed for a given prompt, connects to remote MCP servers on demand, and runs a bounded tool-calling loop.
- **Embedding generation**: Generates vector embeddings from text using Google Gemini so the backend can store and retrieve conversation context.
- **Chat title generation**: Produces concise titles for new conversations from the user's first message.

### How It Processes Requests

For chat requests, the server accepts a user prompt, provider/model selection, per-request provider credentials, encrypted-at-rest (decrypted-in-transit) MCP tool credentials, and pre-retrieved conversation context. When integrations are connected, it uses the LLM to narrow down relevant integrations and tools before opening any MCP connection or exposing full tool JSON schemas, executes any tool calls returned by the model, and loops until the model emits a final text answer or hits the configured round limit.

### Scope Boundaries

| Belongs in `CloudOps-ai-server` | Belongs in Other CloudOps Services |
| --- | --- |
| LLM provider adapters & message translation | User authentication & JWT validation (`CloudOps-backend`) |
| Model catalog filtering & discovery | Persistent storage, chats, & pgvector RAG search (`CloudOps-backend` + Supabase) |
| Dynamic MCP connection, selection & execution | Secret encryption/decryption at rest (`CloudOps-backend`) |
| Vector embedding generation (`/api/context/embed`) | Credential caching & model-list caching (`CloudOps-backend`) |
| Chat title generation (`/api/title`) | UI rendering, login, & tool/provider forms (`CloudOps-frontend`) |

---

## 2. High-Level Architecture

CloudOps AI Server sits strictly behind `CloudOps-backend` as an internal execution service. It holds no database connections, manages no user sessions, and persists no secrets.

```text
+--------------------+
| CloudOps-frontend  |
| (Next.js / React)  |
+---------+----------+
          |  HTTPS + Supabase Bearer JWT
          v
+--------------------+          +--------------------------+
| CloudOps-backend   |<-------->| Supabase (Auth, Postgres |
| (Express / TS)     |          | & pgvector RPC)          |
+---------+----------+          +--------------------------+
          |  Server-to-server HTTP/HTTPS (JSON)
          |  (credentials + pre-retrieved context per request)
          v
+--------------------+
| CloudOps-ai-server |
| (FastAPI / Python) |
+---+------------+---+
    |            |
    |            +----------------------------------+
    v                                               v
+---------------------------+     +---------------------------------+
| External LLM Providers    |     | Remote MCP Servers (HTTP)       |
| - OpenAI                  |     | - GitHub MCP Server             |
| - OpenRouter              |     | - Jenkins MCP Server Plugin     |
| - Anthropic               |     | - Kubernetes MCP Server         |
| - Google Gemini           |     +----------------+----------------+
| - Groq                    |                      |
| - Ollama (public HTTPS)   |                      |
+---------------------------+                      v
                                  +---------------------------------+
                                  | External DevOps Infrastructure  |
                                  | - GitHub API / Repos / Actions  |
                                  | - Jenkins Controller & Jobs     |
                                  | - Kubernetes Cluster            |
                                  +---------------------------------+
```

### Component Responsibilities and Communication

- **Frontend (`CloudOps-frontend`)**: Authenticates users via Supabase Auth, sends chat and configuration requests to the backend with a Bearer JWT, and renders responses. It never communicates directly with the AI server.
- **Backend (`CloudOps-backend`)**: Verifies JWTs, encrypts/decrypts provider and tool credentials (AES-256-GCM), caches decrypted provider keys and discovered model lists, manages chats/messages in Supabase, queries `match_context_chunks` in pgvector for conversation context, and forwards prepared JSON payloads to the AI server.
- **AI Server (`CloudOps-ai-server`)**: Receives per-request credentials and context over HTTP/HTTPS from the backend, translates messages for the target LLM SDK/API, calls remote MCP servers over Streamable HTTP for the duration of a single chat request, and returns JSON results.
- **LLM Providers**: Serve chat completions, tool-calling decisions, model listings, and (for Gemini) text embeddings.
- **MCP Integrations & External Infrastructure**: Expose DevOps operations as MCP tools over HTTP/HTTPS, acting as the bridge between the AI server and live GitHub, Jenkins, and Kubernetes resources.

---

## 3. Low-Level Design

### 3.1 Internal Architecture and Execution Flow

#### Internal AI Server Architecture

```text
                       FastAPI App (app/main.py)
  +-------------------------------------------------------------------+
  |  Startup: discover_integrations() -> registers app/tools/* pkgs   |
  |                                                                   |
  |  HTTP Routes:                                                     |
  |    GET  /health                     -> liveness check             |
  |    GET  /api/providers              -> static provider metadata   |
  |    GET  /api/models/{provider_name} -> provider.get_models()      |
  |    POST /api/chat                   -> 3-stage chat + tool loop   |
  |    POST /api/chat/stream            -> SSE token/tool/done events |
  |    POST /api/title                  -> provider.generate()        |
  |    POST /api/context/embed          -> context/routes.py          |
  +----------+-----------------------+------------------------+-------+
             |                       |                        |
             v                       v                        v
  +---------------------+  +----------------------+  +----------------+
  | app/providers/      |  | app/tools/           |  | app/context/   |
  | __init__.py         |  | loader.py            |  | routes.py      |
  | base.py             |  | integration_registry |  | embeddings.py  |
  | openai.py           |  | selector.py          |  +-------+--------+
  | anthropic.py        |  | manager.py           |          |
  | gemini.py           |  | tool_selector.py     |          |
  | groq.py ------------+->| registry.py          |          |
  |   (model_catalog/   |  | schema.py            |          |
  |    groq.py)         |  | mcp/client.py        |          |
  | ollama.py           |  | github/ jenkins/ k8s/|          |
  +----------+----------+  +----------+-----------+          |
             |                        |                      |
             v                        v                      v
       LLM SDKs / HTTP         Streamable HTTP          Google GenAI
                                 MCP Servers           Embeddings API
```

#### Complete User-Request Execution Lifecycle (`POST /api/chat`)

```text
CloudOps-backend sends ChatRequest:
  { userId, message, provider, model, api_key | ollama_base_url,
    tool_credentials, context }
      |
      v
[1] Resolve AIProvider via app.providers.get_provider(request.provider)
    (Select request.ollama_base_url when provider == "ollama", else api_key)
      |
      v
[2] Stage 1: Filter enabled integrations to those in tool_credentials,
    then call select_integrations() (LLM chooses relevant provider_ids)
      |
      v
[3] Format request.context into [USER] / [ASSISTANT] / [CONTEXT] blocks
    and prepend to request.message -> messages = [{"role": "user", ...}]
      |
      v
[4] Any integrations selected in Stage 1?
    |
    +-- NO  --> provider.chat(messages, tools=None)
    |           --> return { "response": response.content }
    |
    +-- YES --> [5] Stage 2: build_selected_integration_tools() connects
                    ONLY to selected MCP servers & calls list_tools();
                    select_tools() picks needed tool_ids;
                    get_selected_tools() + get_model_tools() extract full
                    JSON schemas for ONLY those selected tools
                        |
                        v
                [6] Stage 3: Tool-Calling Loop (up to MAX_TOOL_ROUNDS)
                    +-------------------------------------------------+
                    | response = provider.chat(messages, model_tools) |
                    |   |                                             |
                    |   +-- No tool_calls --> return { response }     |
                    |   |                                             |
                    |   +-- Has tool_calls:                           |
                    |         append assistant msg + tool_calls       |
                    |         (preserving call.metadata, e.g. Gemini  |
                    |          thought_signature)                     |
                    |         for each call:                          |
                    |           _resolve_tool_id() -> execute_tool()  |
                    |           -> ToolDefinition.execute()           |
                    |           -> Adapter.execute() -> MCPClient     |
                    |           append role="tool" JSON result        |
                    |         (repeat loop)                           |
                    +-------------------------------------------------+
                    (Exceeding MAX_TOOL_ROUNDS raises HTTP 502)
                        |
                        v
                [7] finally: close_user_tools(connections)
                    (disconnects all MCP adapters in reverse order)
```

#### Three-Stage Dynamic MCP Integration, Tool Selection, and Execution Flow

```text
STAGE 1: Integration Selection (No MCP connections opened)
-----------------------------------------------------------------------
  app/tools/loader.py (at startup) -> app/tools/integration_registry.py
       |
       v
  manager.get_user_integration_catalog(tool_credentials)
       |  (provider_id, name, description ONLY; no credentials/schemas)
       v
  selector.select_integrations(provider, message, catalog)
       |  (LLM returns JSON: {"integrations": ["github", ...]})
       v
  Validated list of connected provider_ids (or [] to skip tools)


STAGE 2: Dynamic Tool Selection and Schema Retrieval
-----------------------------------------------------------------------
  manager.build_selected_integration_tools(selected_provider_ids, creds)
       |  (for each selected provider_id only)
       v
  app/tools/<provider>/discover_tools(creds)
       |  -> Adapter.connect() -> MCPClient (Streamable HTTP)
       |  -> Adapter.list_tools() -> tool_bridge wraps each MCP tool
       |     into a ToolDefinition (id, model_definition, execute, raw)
       v
  tool_selector.select_tools(provider, message, tools)
       |  (exposes ONLY tool_id, name, description -- NO input schemas)
       |  (LLM returns JSON: {"tools": ["github.mcp.list_issues", ...]})
       v
  manager.get_selected_tools(tools, selected_tool_ids)
       |  (filters to full ToolDefinition objects for selected IDs)
       v
  registry.get_model_tools(selected_tools)
       |  (extracts full JSON-schema model_definition dicts for the LLM;
       v   the LLM prepares tool call arguments from these schemas)


STAGE 3: Tool Execution (Bounded loop, MAX_TOOL_ROUNDS)
-----------------------------------------------------------------------
  provider.chat(messages, tools=model_tools)
       |  (returns AIResponse with ToolCall list: id, name, arguments,
       v   metadata)
  main._resolve_tool_id(selected_tools, tool_call.name)
       |  (maps model-facing function name e.g. github_mcp_<name>
       v   back to internal ToolDefinition.id e.g. github.mcp.<name>)
  registry.execute_tool(tool_id, arguments, user_id, tools=selected_tools)
       |
       v
  ToolDefinition.execute(arguments, user_id)
       |
       v
  <Provider>MCPAdapter.execute(tool_name, arguments)
       |  (Kubernetes adapter also injects default namespace if omitted)
       v
  MCPClient.call_tool(tool_name, arguments)  ---> Remote MCP Server
       |
       v
  JSON-serialized result (default=str) appended as {"role": "tool", ...}
       |
       v
  Sent back to provider.chat() until response.tool_calls is empty
       |
       v
  manager.close_user_tools(connections) in finally block
```

---

### 3.2 Repository Structure

```text
CloudOps-ai-server/
|
+-- app/
|   +-- config.py
|   +-- main.py
|   |
|   +-- context/
|   |   +-- __init__.py
|   |   +-- embeddings.py
|   |   +-- routes.py
|   |
|   +-- model_catalog/
|   |   +-- __init__.py
|   |   +-- groq.py
|   |
|   +-- providers/
|   |   +-- __init__.py
|   |   +-- base.py
|   |   +-- registry.py
|   |   +-- ollama.py
|   |   +-- openai.py
|   |   +-- anthropic.py
|   |   +-- gemini.py
|   |   +-- groq.py
|   |
|   +-- tools/
|       +-- __init__.py
|       +-- schema.py
|       +-- integration_registry.py
|       +-- loader.py
|       +-- manager.py
|       +-- registry.py
|       +-- selector.py
|       +-- tool_selector.py
|       |
|       +-- mcp/
|       |   +-- __init__.py
|       |   +-- client.py
|       |
|       +-- github/
|       |   +-- __init__.py
|       |   +-- integration.py
|       |   +-- custom/
|       |   |   +-- __init__.py
|       |   +-- mcp/
|       |       +-- __init__.py
|       |       +-- adapter.py
|       |       +-- tool_bridge.py
|       |
|       +-- jenkins/
|       |   +-- __init__.py
|       |   +-- integration.py
|       |   +-- mcp/
|       |       +-- __init__.py
|       |       +-- adapter.py
|       |       +-- tool_bridge.py
|       |
|       +-- kubernetes/
|           +-- __init__.py
|           +-- integration.py
|           +-- mcp/
|               +-- __init__.py
|               +-- adapter.py
|               +-- tool_bridge.py
|
+-- .env.example
+-- requirements.txt
+-- README.md
```

---

### 3.3 Folder-by-Folder and File-by-File Explanation

#### `app/` (Application Root)

Hosts the FastAPI application entry point and centralized configuration. All subpackages plug into `app/main.py`.

**`app/config.py`**
- **Responsibility**: Loads `.env` from the repository root and validates all runtime environment settings.
- **Key Functions & Constants**:
  - Validation helpers: `_positive_float_setting()`, `_positive_int_setting()`, `_nonempty_string_setting()`, `_bounded_int_setting()`.
  - Default models: `OLLAMA_DEFAULT_MODEL`, `OPENAI_DEFAULT_MODEL`, `OPENROUTER_DEFAULT_MODEL`, `GROQ_DEFAULT_MODEL`, `ANTHROPIC_DEFAULT_MODEL`, `GEMINI_DEFAULT_MODEL`.
  - Embedding & loop limits: `GEMINI_EMBEDDING_MODEL`, `GEMINI_EMBEDDING_DIMENSIONS`, `MAX_TOOL_ROUNDS` (bounded 1–50), `ANTHROPIC_MAX_TOKENS`.
  - Timeouts: `OLLAMA_CHAT_*_TIMEOUT_SECONDS`, `OLLAMA_DISCOVERY_*_TIMEOUT_SECONDS`, `MCP_CONNECT_TIMEOUT_SECONDS`, `MCP_READ_TIMEOUT_SECONDS`.
  - `get_github_mcp_url() -> str`: Lazily reads and validates `GITHUB_MCP_URL` (must be HTTPS with no credentials, query parameters, fragments, or CR/LF).
- **Callers / Lifecycle**: Imported at startup by `app/main.py`, provider modules, `app/context/embeddings.py`, and `app/tools/mcp/client.py`. `get_github_mcp_url()` is called only when connecting to GitHub MCP.

**`app/main.py`**
- **Responsibility**: Creates the FastAPI app (`CloudOps AI Server`), mounts the context router, runs `discover_integrations()` at import time, and exposes the core HTTP API.
- **Key Models & Functions**:
  - Request schemas: `ChatRequest` and `TitleRequest`.
  - Endpoints: `health()`, `get_providers()`, `get_models()`, `chat()`, `generate_title()`.
  - `_resolve_tool_id(tools, model_tool_name) -> str`: Matches the model-facing function name in `tool.model_definition["function"]["name"]` back to `tool.id`, raising `ValueError` if unknown.
- **Inputs / Outputs**: Accepts JSON payloads (or headers for `GET /api/models/{provider_name}`) from `CloudOps-backend` and returns JSON dicts.
- **Dependencies / Lifecycle**: Orchestrates `app.providers`, `app.tools.*`, and `app.context.routes`.

*(Note: `app/main.py` contains an unused `from aiohttp import request` import.)*

---

#### `app/context/` (Embedding Generation API)

Exists solely to generate vector embeddings for conversation memory. It does **not** store vectors or execute similarity searches — `CloudOps-backend` owns storage and retrieval via Supabase pgvector.

**`app/context/embeddings.py`**
- **Responsibility**: Calls Google GenAI's async embedding endpoint to produce fixed-dimension float vectors.
- **Key Function**: `async generate_embedding(text: str, api_key: str) -> list[float]`. Rejects empty text or missing API key, requests `GEMINI_EMBEDDING_MODEL` with `output_dimensionality=GEMINI_EMBEDDING_DIMENSIONS`, and validates the returned vector length.
- **Dependencies / Callers**: Uses `google.genai.Client` and `app.config`; called by `app/context/routes.py`.

**`app/context/routes.py`**
- **Responsibility**: Defines the FastAPI `APIRouter` mounted at `/api/context`.
- **Key Components**: `EmbeddingRequest(text, api_key)` and `POST /api/context/embed` (`create_embedding()`). Maps `ValueError` to HTTP `400` and unexpected exceptions to HTTP `502`.

---

#### `app/model_catalog/` (Model Capability Filtering)

Houses provider-specific capability metadata when a provider's `/models` API mixes non-chat models into its listing.

**`app/model_catalog/groq.py`**
- **Responsibility**: Classifies known non-chat Groq models (`text_to_speech`, `speech_to_text`, `moderation`, `compound`) so they are excluded from chat model selection.
- **Key Functions**: `get_groq_model_capabilities(model_id: str) -> set[str]` (defaults unknown models to `{"chat"}`) and `is_groq_chat_model(model_id: str) -> bool`.
- **Callers**: `GroqProvider.get_models()` in `app/providers/groq.py`.

---

#### `app/providers/` (LLM Provider Layer)

Provides a uniform async contract across five LLM backends so the rest of the server remains provider-agnostic during chat, selection stages, title generation, and model discovery.

**`app/providers/__init__.py`**
- **Responsibility**: Instantiates singleton provider adapters (`PROVIDERS`), defines UI-facing `PROVIDER_METADATA` (`id`, `name`, `requires_api_key`), and exposes `get_provider(provider)` (defaults `None` to `"ollama"`) and `get_provider_metadata()`.
- **Callers**: Imported directly by `app/main.py`.

**`app/providers/base.py`**
- **Responsibility**: Defines the shared provider interface and normalized response/error types.
- **Key Types**:
  - `ProviderErrorType(str, Enum)`: Standardized error prefixes (`invalid_api_key`, `rate_limit`, `quota_exceeded`, `model_not_found`, `access_denied`, `provider_unavailable`, `unknown`).
  - `ToolCall` dataclass: `id`, `name`, `arguments`, and `metadata` (preserves provider-specific fields such as Gemini's `thought_signature` across round trips).
  - `AIResponse` dataclass: `content` string and `tool_calls` list.
  - `AIProvider(ABC)`: Abstract `chat(messages, model, api_key, tools) -> AIResponse` and `get_models(api_key) -> list[dict]`, plus concrete `generate(message, model, api_key) -> str` wrapper around `chat()`.

**`app/providers/registry.py`**
- **Responsibility**: Duplicate/legacy provider registry containing `PROVIDERS` and `get_provider()` without `PROVIDER_METADATA`. Not imported anywhere in the active execution path (changes should be made in `app/providers/__init__.py`).

**`app/providers/ollama.py`**
- **Responsibility**: Communicates with a user-hosted Ollama instance over public HTTPS using `httpx.AsyncClient`.
- **Key Functions & Class**:
  - `_get_validated_base_url(value) -> str`: Enforces `https`, public hostname (rejects IPs, `localhost`, `.localhost`, `.local`, `.internal`, missing dots), no credentials, no custom port (only omitted or `443`), no path (beyond `""`/`"/"`), no query, and no fragment.
  - `OllamaProvider`: Sends `POST {base_url}/api/chat` (non-streaming for `chat()`, JSON-line streaming for `stream_chat()`) and `GET {base_url}/api/tags` using separate chat vs. discovery timeouts. Assigns synthetic `ollama-call-{index}` tool call IDs. Receives the base URL via the `api_key` parameter by convention.

**`app/providers/openai.py`**
- **Responsibility**: Wraps `AsyncOpenAI` for chat completions and model listing (`OpenAIProvider`). Passes OpenAI-style `messages` and `tools` directly; safely falls back to `{}` on invalid JSON in tool call arguments. `stream_chat()` uses `stream=True`, yields `StreamText` deltas, and reassembles tool-call fragments with `ToolCallAccumulator`. Maps `APIStatusError` codes (`401`/`403`, `429`, `404`) to `ProviderErrorType`-prefixed `ValueError`s.

**`app/providers/openrouter.py`**
- **Responsibility**: `OpenRouterProvider` subclasses `OpenAIProvider` and targets `https://openrouter.ai/api/v1` with the user's `openrouter` credential. Uses `OPENROUTER_DEFAULT_MODEL` when no model is specified and filters model discovery to models whose output modalities include `text`.

**`app/providers/anthropic.py`**
- **Responsibility**: Wraps `AsyncAnthropic` (`AnthropicProvider`). Translates `tool` role messages into `user` messages containing `tool_result` blocks, assistant `tool_calls` into `tool_use` content blocks, and tool definitions into Anthropic's `input_schema` format. Sends `ANTHROPIC_MAX_TOKENS` on every chat request. Lists models with `display_name or id`.

**`app/providers/gemini.py`**
- **Responsibility**: Wraps `google.genai.Client` (`GeminiProvider`). Translates OpenAI-style messages into Gemini `contents` (`user` / `model` / `function_call` / `function_response`), maps tool parameter schemas via `parameters_json_schema`, and preserves `part.thought_signature` inside `ToolCall.metadata`. Assigns synthetic `gemini-call-{index}` IDs. Lists text models stripping the leading `models/` prefix from `model.name`, excluding models without `generateContent` support, legacy 1.x/2.x generations (rejected for new API keys), and TTS, embedding, image, video, audio, music, transcription, robotics, research, agent, and live models. Preferred stable Gemini models are returned first so the UI defaults to a working model.

**`app/providers/groq.py`**
- **Responsibility**: Wraps `AsyncGroq` (`GroqProvider`). Strips `<think>...</think>` blocks from chat responses when present, filters `get_models()` via `is_groq_chat_model()`, and includes `owned_by` in model entries.

---

#### `app/tools/` (Dynamic Tool Discovery, Selection, and Execution Framework)

Implements the provider-neutral tool abstraction and the three-stage dynamic MCP flow.

**`app/tools/schema.py`**
- **Responsibility**: Defines the canonical `ToolDefinition` dataclass shared by MCP and any future custom tools.
- **Fields**: `id` (e.g., `github.mcp.<name>`), `provider_id`, `source` (`"custom" | "mcp"`), `model_definition` (OpenAI-style function schema sent to the LLM), `execute(arguments, user_id)` async callable, `requires_connection`, and `raw_definition`.

**`app/tools/integration_registry.py`**
- **Responsibility**: In-memory registry mapping `provider_id` to integration metadata dicts and async discoverer functions.
- **Key Functions**: `register_integration()`, `get_integration()`, `get_all_integrations()`, `get_discoverer()`, and `get_integration_catalog()` (returns only `provider_id`, `name`, `description` for enabled integrations — never credentials, schemas, or discoverers).

**`app/tools/loader.py`**
- **Responsibility**: Auto-discovers integration subpackages under `app.tools` at server startup (`discover_integrations()`).
- **Behavior**: Iterates packages via `pkgutil.iter_modules` (skipping names starting with `_`), imports `app.tools.<provider_id>.integration` to locate a dict attribute ending in `_INTEGRATION`, imports `discover_tools` from `app.tools.<provider_id>` (if present), and registers both in `integration_registry`.

**`app/tools/manager.py`**
- **Responsibility**: Request-scoped lifecycle manager for filtering connected integrations, opening selected MCP connections, slicing selected tools, and tearing down connections.
- **Key Functions**:
  - `get_user_integration_catalog(tool_credentials)`: Filters `get_integration_catalog()` to `provider_id`s present in `tool_credentials`. Opens no connections.
  - `async build_selected_integration_tools(selected_provider_ids, tool_credentials) -> (tools, connections)`: Invokes each selected integration's discoverer and collects open adapter handles for cleanup.
  - `get_selected_tools(tools, selected_tool_ids)`: Returns only full `ToolDefinition` objects matching Stage 2 selections.
  - `async close_user_tools(connections)`: Calls `disconnect()` in reverse connection order.
  - `async build_user_tools(...)`: Earlier non-staged helper that discovers all connected integrations at once; unused in `app/main.py`.

**`app/tools/registry.py`**
- **Responsibility**: Extracts model-facing definitions and executes tools, supporting both a global `_tools` registry and request-scoped tool lists.
- **Key Functions**: `get_model_tools(tools)` (returns `[tool.model_definition for tool in tools]`) and `async execute_tool(tool_id, arguments, user_id, tools)` (looks up and awaits `tool.execute`). Also exports global helpers (`register_tool`, `unregister_tool`, `get_tool`, `get_all_tools`), which are not populated in the request-scoped MCP flow.

**`app/tools/selector.py`**
- **Responsibility**: Implements Stage 1 LLM-based integration selection.
- **Key Function**: `async select_integrations(provider, message, integrations, model, api_key) -> list[str]`. Short-circuits to `[]` if no integrations are connected. Prompts the LLM to return `{"integrations": [...]}`, strips Markdown code fences via `_parse_json_response()`, validates the JSON shape, deduplicates, and discards unknown `provider_id`s.

**`app/tools/tool_selector.py`**
- **Responsibility**: Implements Stage 2 LLM-based tool selection.
- **Key Function**: `async select_tools(provider, message, tools, model, api_key) -> list[str]`. Builds a compact catalog with only `tool_id`, `name`, and `description` (omitting parameter schemas), prompts the LLM to return `{"tools": [...]}`, strips code fences, and filters out any IDs not in the discovered tool list.

---

#### `app/tools/mcp/` (Shared MCP Transport Client)

Encapsulates the low-level MCP SDK lifecycle so every integration adapter uses the same HTTP transport and timeout configuration.

**`app/tools/mcp/client.py`**
- **Responsibility**: `MCPClient` wraps `mcp.Client` over `streamable_http_client` with an `httpx2.AsyncClient` and manages async resources via `AsyncExitStack`.
- **Key Methods**: `connect()` (idempotent; configures `MCP_CONNECT_TIMEOUT_SECONDS` and `MCP_READ_TIMEOUT_SECONDS`), `disconnect()` (closes exit stack and resets state), `list_tools() -> list`, and `call_tool(tool_name, arguments)`.

---

#### `app/tools/github/`, `app/tools/jenkins/`, and `app/tools/kubernetes/` (MCP Integration Packages)

Each integration follows the same plugin layout required by `app/tools/loader.py`:

- `__init__.py`: Exposes `async discover_tools(credentials)` delegating to `mcp.discover_<provider>_mcp_tools(credentials)`.
- `integration.py`: Declares `<PROVIDER>_INTEGRATION` metadata (`provider_id`, `name`, `description`, `source_type: "mcp"`, and `connection_schema.fields`).
- `mcp/__init__.py`: Instantiates the adapter, connects, lists tools, wraps each via `tool_bridge`, and returns `(tools, adapter)`.
- `mcp/adapter.py`: Validates credentials, builds endpoint URL and auth headers, and wraps `MCPClient`.
- `mcp/tool_bridge.py`: Wraps an MCP tool into a `ToolDefinition` with `id="<provider>.mcp.<tool_name>"`, model-facing name `"<provider>_mcp_<tool_name>"`, untouched `description` and `input_schema`, and `raw_definition` via `mcp_tool.model_dump(by_alias=True, exclude_none=False)`.

Integration-specific differences:

| Integration | Endpoint Resolution | Auth Header | Notable Details |
| --- | --- | --- | --- |
| **GitHub** (`github/`) | `get_github_mcp_url()` from `GITHUB_MCP_URL` (HTTPS only) | `Bearer <personal_access_token>` | Contains empty `custom/` placeholder package (no custom tools). `discover_github_mcp_tools()` does not wrap connect/list in `try/except: await adapter.disconnect()` (unlike Jenkins/Kubernetes). |
| **Jenkins** (`jenkins/`) | `jenkins_url` (HTTP/HTTPS); appends `/mcp-server/mcp` if missing | `Basic base64(username:api_token)` | Targets the official Jenkins MCP Server plugin. Cleans up adapter on discovery failure. |
| **Kubernetes** (`kubernetes/`) | `mcp_server_url` (HTTP/HTTPS); appends `/mcp` if missing | `Bearer <service_account_token>` | Accepts optional `namespace`; `KubernetesMCPAdapter.execute()` injects `namespace` into arguments whenever configured and absent. Tracks `_namespace_aware_tools` in `tool_bridge.py` (though `execute()` does not currently check that set before injecting). Cleans up adapter on discovery failure. |

---

### 3.4 Important Internal Implementation Details

#### API Routes Summary

| Method & Path | Handler | Purpose | Error Behavior |
| --- | --- | --- | --- |
| `GET /health` | `app/main.py` | Service liveness check (`{"status": "ok", "service": "ai-server"}`) | — |
| `GET /api/providers` | `app/main.py` | Returns `PROVIDER_METADATA` list | — |
| `GET /api/models/{provider_name}` | `app/main.py` | Discovers models; reads `X-Ollama-Base-Url` (Ollama) or `Authorization: Bearer ...` (others) | Returns HTTP `200` with `{"error": ...}` on `ValueError` or `Exception` |
| `POST /api/chat` | `app/main.py` | Runs 3-stage MCP chat flow and tool-calling loop | `ValueError` -> `400`; loop overflow or unhandled error -> `502` |
| `POST /api/chat/stream` | `app/main.py` | Same flow as `/api/chat`, streamed as SSE (`token`, `tool_start`, `tool_result`, `done`, `error` events) | Pre-stream setup errors -> `400`/`502` JSON; mid-stream failures -> `error` event |
| `POST /api/title` | `app/main.py` | Generates a 3–6 word chat title via `provider.generate()` | `ValueError` -> `400`; unhandled error -> `502` |
| `POST /api/context/embed` | `app/context/routes.py` | Generates Gemini embedding vector | `ValueError` -> `400`; unhandled error -> `502` |

#### Context Handling

`CloudOps-ai-server` does not perform vector storage or retrieval. For `POST /api/chat`, `CloudOps-backend` passes pre-retrieved chunks in `request.context` (each expected to have `content` and optional `metadata.role`). The AI server labels entries as `[USER]`, `[ASSISTANT]`, or `[CONTEXT]` and wraps them with system-like instructions inside the initial `user` message telling the model to treat `[USER]` entries as user statements and `[ASSISTANT]` entries as non-authoritative prior outputs.

#### Authentication, Security, and Connection Management

- **No inbound auth or CORS middleware**: This server assumes it is called server-to-server by `CloudOps-backend`. (Note: `FRONTEND_URL`, `APP_NAME`, and `APP_ENV` appear in `.env.example` but are not read by the codebase.)
- **Per-request credentials**: Provider API keys, Ollama URLs, and MCP credentials arrive on every request and are never persisted or cached here.
- **SSRF & URL hardening**: Both `OllamaProvider` (public HTTPS hostnames only, no IPs/localhost/paths/ports) and `get_github_mcp_url()` (HTTPS only, no credentials/query/fragment/CR/LF) enforce strict URL validation. Jenkins and Kubernetes allow `http` or `https` so private/cluster-internal endpoints work.
- **Request-scoped MCP connections**: Adapters are created inside `build_selected_integration_tools()` and always closed in the `finally` block of `chat()`.

#### Error Handling and Validation

- Providers normalize SDK/HTTP failures into `ValueError` messages prefixed with `ProviderErrorType` values (e.g., `invalid_api_key: ...`, `rate_limit: ...`). The backend and frontend rely on this convention to detect invalid API keys.
- Stage 1 (`select_integrations`) and Stage 2 (`select_tools`) require valid JSON objects; malformed LLM output raises `ValueError` (mapped to HTTP `400`).
- Unhandled exceptions in `chat()` print full tracebacks to stdout and return HTTP `502` with only the exception class name (`AI request failed: <TypeName>`) to avoid leaking sensitive details.
- Tool arguments serialized back from the LLM use `json.dumps(result, default=str)` so non-JSON-native MCP return objects do not crash the loop.

#### Extending Providers or Integrations (Contracts to Preserve)

- **Adding an LLM Provider**:
  1. Subclass `AIProvider` in `app/providers/<name>.py`, implementing `chat()` and `get_models()`.
  2. Return `AIResponse` containing `ToolCall` objects (storing any provider-specific round-trip state in `ToolCall.metadata`).
  3. Prefix raised `ValueError` messages with `ProviderErrorType` values.
  4. Register the singleton in `PROVIDERS` and add its metadata entry to `PROVIDER_METADATA` in `app/providers/__init__.py` (not `registry.py`).
  5. Add any default model setting in `app/config.py`.
- **Adding an MCP Integration**:
  1. Create `app/tools/<provider_id>/` (name must not start with `_`).
  2. Add `integration.py` exporting a dict variable ending in `_INTEGRATION` with `provider_id`, `name`, `description`, `source_type: "mcp"`, and `connection_schema`.
  3. Add `__init__.py` exporting `async def discover_tools(credentials)` returning `(list[ToolDefinition], adapter)`.
  4. Implement `mcp/adapter.py` using `app.tools.mcp.client.MCPClient` (with `connect`, `disconnect`, `list_tools`, `execute`) and `mcp/tool_bridge.py` returning `ToolDefinition`s with unique `id` and `model_definition["function"]["name"]` (required by `_resolve_tool_id()`).
  5. Wrap `connect()`/`list_tools()` in `try/except: await adapter.disconnect(); raise` to avoid leaked HTTP sessions on failed discovery.
  6. No changes to `app/main.py` or `app/tools/loader.py` are needed — auto-discovery registers the package on restart.

---

## 4. Setup and Development

### Prerequisites

- Python 3.11+ (uses `X | Y` union type syntax and modern async libraries).
- `pip` and `venv`.
- At least one configured LLM provider credential (or a publicly reachable HTTPS Ollama endpoint).
- Network access to any remote MCP servers you intend to connect (GitHub, Jenkins, or Kubernetes).

### Local Installation

```bash
git clone <repository-url>
cd CloudOps-ai-server

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### Environment Variables

Copy the example file and fill in your values:

```bash
cp .env.example .env
```

Variables actively read by `app/config.py`:

| Variable | Default in `app/config.py` | Purpose |
| --- | --- | --- |
| `GITHUB_MCP_URL` | *(required when using GitHub)* | Valid HTTPS URL for GitHub's hosted MCP server (e.g., `https://api.githubcopilot.com/mcp/`) |
| `OLLAMA_DEFAULT_MODEL` | `qwen3` | Fallback model when request omits `model` |
| `OPENAI_DEFAULT_MODEL` | `gpt-4.1-mini` | Fallback OpenAI model |
| `OPENROUTER_DEFAULT_MODEL` | `openai/gpt-4o-mini` | Fallback OpenRouter model |
| `GROQ_DEFAULT_MODEL` | `openai/gpt-oss-20b` | Fallback Groq model |
| `ANTHROPIC_DEFAULT_MODEL` | `claude-sonnet-4-5` | Fallback Anthropic model |
| `GEMINI_DEFAULT_MODEL` | `gemini-3.5-flash-lite` | Fallback Gemini model |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-2` | Gemini embedding model |
| `GEMINI_EMBEDDING_DIMENSIONS` | `768` | Output vector size (must match backend pgvector index) |
| `MAX_TOOL_ROUNDS` | `10` | Max tool-calling iterations per chat request (`1`–`50`) |
| `OLLAMA_CHAT_CONNECT_TIMEOUT_SECONDS` | `30.0` | Ollama chat connect timeout |
| `OLLAMA_CHAT_READ_TIMEOUT_SECONDS` | `1800.0` | Ollama chat read timeout |
| `OLLAMA_CHAT_WRITE_TIMEOUT_SECONDS` | `30.0` | Ollama chat write timeout |
| `OLLAMA_CHAT_POOL_TIMEOUT_SECONDS` | `30.0` | Ollama chat pool timeout |
| `OLLAMA_DISCOVERY_CONNECT_TIMEOUT_SECONDS` | `5.0` | Ollama model discovery connect timeout |
| `OLLAMA_DISCOVERY_READ_TIMEOUT_SECONDS` | `30.0` | Ollama model discovery read timeout |
| `OLLAMA_DISCOVERY_WRITE_TIMEOUT_SECONDS` | `5.0` | Ollama model discovery write timeout |
| `OLLAMA_DISCOVERY_POOL_TIMEOUT_SECONDS` | `5.0` | Ollama model discovery pool timeout |
| `MCP_CONNECT_TIMEOUT_SECONDS` | `30.0` | MCP HTTP connect timeout |
| `MCP_READ_TIMEOUT_SECONDS` | `300.0` | MCP HTTP read timeout |
| `ANTHROPIC_MAX_TOKENS` | `4096` | `max_tokens` sent to Anthropic messages API |

*(`.env.example` also defines `APP_NAME`, `APP_ENV`, and `FRONTEND_URL`, which are not currently referenced in the Python source.)*

### Starting the Server

Start Uvicorn from the repository root (port `8000` matches `CloudOps-backend`'s default `AI_SERVER_URL`):

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### API Documentation

Once running, FastAPI automatically serves interactive documentation:

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
- OpenAPI JSON: `http://localhost:8000/openapi.json`

### Basic Verification

No automated test suite currently exists in this repository. Verify the running service with `curl`:

```bash
# Liveness check
curl http://localhost:8000/health

# Registered LLM providers
curl http://localhost:8000/api/providers

# Discover models (example: OpenAI)
curl -H "Authorization: Bearer <your-api-key>" \
  http://localhost:8000/api/models/openai

# Generate a chat response without tools
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "userId": "dev-user",
    "provider": "openai",
    "model": "gpt-4.1-mini",
    "api_key": "<your-api-key>",
    "message": "Summarize what readiness probes do in Kubernetes."
  }'
```
