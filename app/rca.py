from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
from typing import Any, AsyncIterator

from app.config import MAX_TOOL_ROUNDS
from app.providers.base import (
    AIProvider,
    AIResponse,
    StreamFinal,
    StreamText,
    ToolCall,
)
from app.tools.manager import (
    build_selected_integration_tools,
    close_user_tools,
    get_selected_tools,
    get_user_integration_catalog,
)
from app.tools.registry import execute_tool, get_model_tools
from app.tools.selector import select_integrations
from app.tools.tool_selector import select_tools


DEFAULT_LOOKBACK_MINUTES = 60
MAX_RCA_TOOL_ROUNDS = 4
MAX_BASELINE_TOOLS_PER_INTEGRATION = 4
MAX_EVIDENCE_ITEMS = 40


@dataclass
class RCARequestData:
    user_id: str
    symptom: str
    service: str | None = None
    started_at: str | None = None
    lookback_minutes: int = DEFAULT_LOOKBACK_MINUTES
    provider: str | None = None
    model: str | None = None
    api_key: str | None = None
    ollama_base_url: str | None = None
    tool_credentials: dict[str, dict[str, object]] = field(default_factory=dict)
    context: list[dict] = field(default_factory=list)


@dataclass
class PreparedRCA:
    provider: AIProvider
    provider_api_key: str | None
    model: str | None
    user_id: str
    symptom: str
    service: str | None
    window_start: str
    window_end: str
    lookback_minutes: int
    selected_integrations: list[str]
    selected_tools: list
    model_tools: list[dict]
    connections: list = field(default_factory=list)
    context_text: str = ""


def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload, default=str)}\n\n"


def _parse_time(value: str | None) -> datetime:
    if not value:
        return datetime.now(timezone.utc)
    try:
        normalized = value.replace("Z", "+00:00")
        parsed = datetime.fromisoformat(normalized)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except ValueError:
        return datetime.now(timezone.utc)


def _build_context_text(context: list[dict]) -> str:
    if not context:
        return ""
    parts = []
    for item in context[:5]:
        content = (item.get("content") or "").strip()
        if not content:
            continue
        metadata = item.get("metadata") or {}
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {}
        role = metadata.get("role", "context") if isinstance(metadata, dict) else "context"
        label = "USER" if role == "user" else "ASSISTANT" if role == "assistant" else "CONTEXT"
        parts.append(f"[{label}]\n{content[:1500]}")
    return "\n\n".join(parts)


def _tool_name(tool: Any) -> str:
    function = tool.model_definition.get("function", {})
    return function.get("name") or tool.id


def _tool_description(tool: Any) -> str:
    function = tool.model_definition.get("function", {})
    return (function.get("description") or "").lower()


def _score_tool(tool: Any, keywords: list[str]) -> int:
    haystack = f"{_tool_name(tool).lower()} {_tool_description(tool)} {tool.id.lower()}"
    score = 0
    for keyword in keywords:
        if keyword in haystack:
            score += 1
    return score


def _pick_tools(tools: list[Any], keywords: list[str], limit: int) -> list[Any]:
    scored: list[tuple[int, Any]] = []
    for tool in tools:
        if not _is_read_only_tool(tool):
            continue
        score = _score_tool(tool, keywords)
        if score > 0:
            scored.append((score, tool))
    scored.sort(key=lambda item: (-item[0], _tool_name(item[1])))
    picked: list[Any] = []
    seen: set[str] = set()
    for _, tool in scored:
        if tool.id in seen:
            continue
        picked.append(tool)
        seen.add(tool.id)
        if len(picked) >= limit:
            break
    return picked


def _is_read_only_tool(tool: Any) -> bool:
    name = _tool_name(tool).lower()
    desc = _tool_description(tool)
    blocked = ["create", "delete", "update", "patch", "apply", "remove", "restart", "scale", "trigger", "cancel", "merge", "close", "write", "post", "put"]
    if any(word in name for word in blocked):
        # allow "get", "list", "describe" style names containing no blocked action
        pass
    # safer allowlist approach
    safe_hints = ["get", "list", "describe", "read", "search", "logs", "events", "status", "show", "fetch"]
    if not any(h in name or h in desc for h in safe_hints):
        return False
    if any(word in name.split("_") for word in blocked):
        return False
    return True


def _baseline_tools_for_provider(provider_id: str, tools: list[Any]) -> list[Any]:
    keywords_by_provider = {
        "kubernetes": [
            ["pod", "pods", "list", "get"],
            ["event", "events"],
            ["log", "logs"],
            ["deployment", "deployments", "rollout", "status"],
            ["describe", "namespace", "service"],
        ],
        "github": [
            ["commit", "commits", "list"],
            ["pull", "pr", "pulls"],
            ["issue", "issues"],
            ["workflow", "run", "actions", "check"],
        ],
        "jenkins": [
            ["build", "builds", "job", "jobs", "list"],
            ["queue", "last", "recent"],
            ["log", "console", "output"],
            ["pipeline", "status"],
        ],
    }
    groups = keywords_by_provider.get(provider_id, [["list", "get", "status"]])
    picked: list[Any] = []
    seen: set[str] = set()
    for group in groups:
        matches = _pick_tools(tools, group, 1)
        for tool in matches:
            if tool.id in seen:
                continue
            picked.append(tool)
            seen.add(tool.id)
            if len(picked) >= MAX_BASELINE_TOOLS_PER_INTEGRATION:
                return picked
    # fallback: first few tools
    for tool in tools:
        if tool.id in seen or not _is_read_only_tool(tool):
            continue
        picked.append(tool)
        seen.add(tool.id)
        if len(picked) >= min(2, MAX_BASELINE_TOOLS_PER_INTEGRATION):
            break
    return picked


def _default_args_for_tool(tool: Any, service: str | None) -> dict[str, Any]:
    schema = (
        tool.model_definition.get("function", {}).get("parameters")
        or tool.raw_definition.get("inputSchema")
        or {}
    )
    properties = schema.get("properties") or {}
    required = schema.get("required") or []
    args: dict[str, Any] = {}

    def maybe_set(name: str, value: Any) -> None:
        if name in properties and value is not None:
            args[name] = value

    service_value = service or ""
    for name in properties:
        lower = name.lower()
        if lower in {"namespace", "ns"}:
            args.setdefault(name, "default")
        elif lower in {"limit", "per_page", "page_size", "max_results", "tail_lines"}:
            args.setdefault(name, 10)
        elif lower in {"owner", "repo", "repository"} and "/" in service_value:
            owner, repo = service_value.split("/", 1)
            if lower == "owner":
                args.setdefault(name, owner)
            else:
                args.setdefault(name, repo)
        elif service_value and lower in {"pod", "pod_name", "name", "deployment", "service", "job", "job_name", "query", "search"}:
            # only prefill generic names when it's plausibly safe
            if lower in {"query", "search"}:
                args.setdefault(name, service_value)

    # ensure required string fields have some value when obvious
    for name in required:
        if name in args:
            continue
        prop = properties.get(name) or {}
        ptype = prop.get("type")
        lower = name.lower()
        if ptype == "string":
            if lower in {"namespace", "ns"}:
                args[name] = "default"
            elif service_value and lower in {"query", "search"}:
                args[name] = service_value
        elif ptype == "integer" and lower in {"limit", "per_page", "page_size", "max_results", "tail_lines"}:
            args[name] = 10

    # don't send unknown required args; let the model follow up if needed
    missing_required = [name for name in required if name not in args]
    if missing_required:
        return {}
    return args


def _summarize_result(result: Any, limit: int = 700) -> str:
    try:
        text = json.dumps(result, default=str)
    except Exception:
        text = str(result)
    text = " ".join(text.split())
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def _assistant_tool_message(response: AIResponse) -> dict:
    assistant_tool_calls = []
    for tool_call in response.tool_calls:
        item = {
            "id": tool_call.id,
            "type": "function",
            "function": {
                "name": tool_call.name,
                "arguments": json.dumps(tool_call.arguments),
            },
        }
        if tool_call.metadata:
            item["metadata"] = tool_call.metadata
        assistant_tool_calls.append(item)
    return {
        "role": "assistant",
        "content": response.content,
        "tool_calls": assistant_tool_calls,
    }


def _resolve_tool_id(tools: list[Any], model_tool_name: str) -> str:
    for tool in tools:
        function = tool.model_definition.get("function", {})
        if function.get("name") == model_tool_name:
            return tool.id
    raise ValueError(f"Model requested unknown tool: {model_tool_name}")


async def _execute_tool_call(tool_call: ToolCall, selected_tools: list[Any], user_id: str):
    return await execute_tool(
        tool_id=_resolve_tool_id(selected_tools, tool_call.name),
        arguments=tool_call.arguments,
        user_id=user_id,
        tools=selected_tools,
    )


def _build_rca_system_prompt(prepared: PreparedRCA) -> str:
    return f"""You are CloudOps RCA Copilot.
Investigate the incident using only the evidence provided by tool results and context.
Do not guess. Every claim in the report must be tied to evidence or clearly marked as unknown.

Incident:
- Service: {prepared.service or 'unknown'}
- Symptom: {prepared.symptom}
- Window: {prepared.window_start} to {prepared.window_end} (lookback {prepared.lookback_minutes} minutes)

Rules:
- Prefer read-only investigation.
- If evidence is missing, say what is missing.
- Use tools when they can provide missing evidence.
- When you have enough evidence, stop calling tools and return the final report as markdown.
- Final report sections:
  ## Summary
  ## Suspected Root Cause
  ## Confidence
  ## Evidence Timeline
  ## Impact
  ## Recommended Remediation
  ## Verification Steps
  ## Open Questions / Missing Evidence
"""


def _report_prompt(evidence: list[dict], prepared: PreparedRCA) -> str:
    evidence_json = json.dumps(evidence[-MAX_EVIDENCE_ITEMS:], default=str)
    context_block = f"\n\nRelevant context:\n{prepared.context_text}" if prepared.context_text else ""
    return f"""Produce the final RCA report now.

Collected evidence (JSON):
{evidence_json}
{context_block}

Return markdown only."""


async def prepare_rca(request: RCARequestData, get_provider) -> PreparedRCA:
    provider = get_provider(request.provider)
    provider_api_key = request.ollama_base_url if (request.provider or "ollama") == "ollama" else request.api_key

    window_end = _parse_time(request.started_at)
    window_start = window_end - timedelta(minutes=max(5, min(request.lookback_minutes, 10080)))
    context_text = _build_context_text(request.context)

    integration_catalog = get_user_integration_catalog(tool_credentials=request.tool_credentials)
    selected_integrations = await select_integrations(
        provider=provider,
        message=f"RCA investigation. Service: {request.service or 'unknown'}. Symptom: {request.symptom}",
        integrations=integration_catalog,
        model=request.model,
        api_key=provider_api_key,
    )

    connections = []
    selected_tools = []
    model_tools = []
    try:
        if selected_integrations:
            tools, connections = await build_selected_integration_tools(
                selected_provider_ids=selected_integrations,
                tool_credentials=request.tool_credentials,
            )
            # expose a broad but bounded set for RCA; model can still choose.
            # also keep full discovered tools available for lookup by id.
            # select a manageable subset for model exposure
            ranked = []
            for tool in tools:
                score = _score_tool(tool, ["log", "event", "pod", "deploy", "build", "commit", "pull", "issue", "status", "describe", "list", "get"])
                ranked.append((score, tool))
            ranked.sort(key=lambda item: (-item[0], _tool_name(item[1])))
            picked = [tool for _, tool in ranked[:40]] or tools[:40]
            selected_tools = picked
            model_tools = get_model_tools(selected_tools)
        return PreparedRCA(
            provider=provider,
            provider_api_key=provider_api_key,
            model=request.model,
            user_id=request.user_id,
            symptom=request.symptom,
            service=request.service,
            window_start=window_start.isoformat(),
            window_end=window_end.isoformat(),
            lookback_minutes=max(5, min(request.lookback_minutes, 10080)),
            selected_integrations=selected_integrations,
            selected_tools=selected_tools,
            model_tools=model_tools,
            connections=connections,
            context_text=context_text,
        )
    except BaseException:
        await close_user_tools(connections)
        raise


async def stream_rca(prepared: PreparedRCA) -> AsyncIterator[str]:
    evidence: list[dict] = []
    try:
        yield _sse_event({"type": "stage", "stage": "planning", "message": "Planning RCA investigation"})
        yield _sse_event({
            "type": "rca_context",
            "service": prepared.service,
            "symptom": prepared.symptom,
            "windowStart": prepared.window_start,
            "windowEnd": prepared.window_end,
            "lookbackMinutes": prepared.lookback_minutes,
            "integrations": prepared.selected_integrations,
        })

        if not prepared.selected_integrations:
            yield _sse_event({"type": "stage", "stage": "synthesizing", "message": "No connected integrations selected; generating best-effort report"})
        else:
            yield _sse_event({"type": "stage", "stage": "collecting_evidence", "message": "Collecting evidence from connected tools"})

            # Baseline deterministic collection.
            tools_by_provider: dict[str, list[Any]] = {}
            for tool in prepared.selected_tools:
                tools_by_provider.setdefault(tool.provider_id, []).append(tool)
            # also include discovered-but-not-exposed? we only have selected_tools; enough.
            for provider_id in prepared.selected_integrations:
                provider_tools = tools_by_provider.get(provider_id, [])
                baseline = _baseline_tools_for_provider(provider_id, provider_tools)
                for tool in baseline:
                    args = _default_args_for_tool(tool, prepared.service)
                    # Skip tools where we couldn't satisfy required args.
                    schema = tool.model_definition.get("function", {}).get("parameters") or {}
                    required = schema.get("required") or []
                    if any(name not in args for name in required):
                        continue
                    tool_call_id = f"baseline-{provider_id}-{_tool_name(tool)}"
                    name = _tool_name(tool)
                    yield _sse_event({"type": "tool_start", "id": tool_call_id, "name": name, "provider": provider_id})
                    started = datetime.now(timezone.utc)
                    try:
                        result = await execute_tool(
                            tool_id=tool.id,
                            arguments=args,
                            user_id=prepared.user_id,
                            tools=prepared.selected_tools,
                        )
                        duration_ms = int((datetime.now(timezone.utc) - started).total_seconds() * 1000)
                        summary = _summarize_result(result)
                        evidence.append({
                            "source": provider_id,
                            "tool": name,
                            "arguments": args,
                            "ok": True,
                            "summary": summary,
                            "result": result,
                        })
                        yield _sse_event({
                            "type": "tool_result",
                            "id": tool_call_id,
                            "name": name,
                            "provider": provider_id,
                            "ok": True,
                            "durationMs": duration_ms,
                            "summary": summary,
                        })
                        yield _sse_event({
                            "type": "evidence",
                            "source": provider_id,
                            "tool": name,
                            "ok": True,
                            "summary": summary,
                        })
                    except Exception as error:
                        duration_ms = int((datetime.now(timezone.utc) - started).total_seconds() * 1000)
                        summary = str(error)
                        evidence.append({
                            "source": provider_id,
                            "tool": name,
                            "arguments": args,
                            "ok": False,
                            "summary": summary,
                        })
                        yield _sse_event({
                            "type": "tool_result",
                            "id": tool_call_id,
                            "name": name,
                            "provider": provider_id,
                            "ok": False,
                            "durationMs": duration_ms,
                            "summary": summary[:500],
                        })

        # LLM follow-up + synthesis loop.
        yield _sse_event({"type": "stage", "stage": "synthesizing", "message": "Analyzing evidence and generating RCA report"})

        messages: list[dict] = [
            {"role": "system", "content": _build_rca_system_prompt(prepared)},
            {
                "role": "user",
                "content": (
                    f"Investigate this incident.\nService: {prepared.service or 'unknown'}\n"
                    f"Symptom: {prepared.symptom}\nTime window: {prepared.window_start} to {prepared.window_end}\n"
                    f"Connected integrations: {', '.join(prepared.selected_integrations) or 'none'}\n\n"
                    f"Baseline evidence already collected:\n{json.dumps(evidence[-MAX_EVIDENCE_ITEMS:], default=str)}\n\n"
                    + (f"Relevant context:\n{prepared.context_text}\n\n" if prepared.context_text else "")
                    + "If you need more evidence, call a relevant tool. Otherwise return the final RCA markdown report."
                ),
            },
        ]

        rounds = MAX_RCA_TOOL_ROUNDS if prepared.selected_integrations else 1
        final_report = ""
        for _ in range(rounds):
            response = await prepared.provider.chat(
                messages=messages,
                model=prepared.model,
                api_key=prepared.provider_api_key,
                tools=prepared.model_tools or None,
            )
            if not response.tool_calls:
                final_report = response.content or ""
                break

            messages.append(_assistant_tool_message(response))
            for tool_call in response.tool_calls:
                name = tool_call.name
                provider_id = "tool"
                for tool in prepared.selected_tools:
                    fn = tool.model_definition.get("function", {})
                    if fn.get("name") == name:
                        provider_id = tool.provider_id
                        break
                yield _sse_event({"type": "tool_start", "id": tool_call.id, "name": name, "provider": provider_id})
                started = datetime.now(timezone.utc)
                try:
                    result = await _execute_tool_call(tool_call, prepared.selected_tools, prepared.user_id)
                    duration_ms = int((datetime.now(timezone.utc) - started).total_seconds() * 1000)
                    summary = _summarize_result(result)
                    evidence.append({"source": provider_id, "tool": name, "arguments": tool_call.arguments, "ok": True, "summary": summary, "result": result})
                    yield _sse_event({"type": "tool_result", "id": tool_call.id, "name": name, "provider": provider_id, "ok": True, "durationMs": duration_ms, "summary": summary})
                    yield _sse_event({"type": "evidence", "source": provider_id, "tool": name, "ok": True, "summary": summary})
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": name,
                        "content": json.dumps(result, default=str),
                    })
                except Exception as error:
                    duration_ms = int((datetime.now(timezone.utc) - started).total_seconds() * 1000)
                    summary = str(error)
                    evidence.append({"source": provider_id, "tool": name, "arguments": tool_call.arguments, "ok": False, "summary": summary})
                    yield _sse_event({"type": "tool_result", "id": tool_call.id, "name": name, "provider": provider_id, "ok": False, "durationMs": duration_ms, "summary": summary[:500]})
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": name,
                        "content": json.dumps({"error": summary}, default=str),
                    })
        else:
            # max rounds reached; ask for report without tools
            messages.append({"role": "user", "content": _report_prompt(evidence, prepared)})
            response = await prepared.provider.chat(
                messages=messages,
                model=prepared.model,
                api_key=prepared.provider_api_key,
                tools=None,
            )
            final_report = response.content or ""

        if not final_report:
            messages.append({"role": "user", "content": _report_prompt(evidence, prepared)})
            response = await prepared.provider.chat(
                messages=messages,
                model=prepared.model,
                api_key=prepared.provider_api_key,
                tools=None,
            )
            final_report = response.content or "No RCA report was generated."

        yield _sse_event({"type": "report", "report": final_report, "evidenceCount": len(evidence)})
        yield _sse_event({"type": "done", "response": final_report})

    except Exception as error:
        yield _sse_event({"type": "error", "message": str(error)})
    finally:
        await close_user_tools(prepared.connections)
