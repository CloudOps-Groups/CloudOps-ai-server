import math
import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(PROJECT_ROOT / ".env.local", override=True)


def _positive_float_setting(name: str, default: float) -> float:
    value = os.getenv(name)

    try:
        parsed = float(value) if value is not None else default
    except ValueError as error:
        raise ValueError(
            f"{name} must be a positive number"
        ) from error

    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{name} must be greater than zero")

    return parsed


def _positive_int_setting(name: str, default: int) -> int:
    value = os.getenv(name)

    try:
        parsed = int(value) if value is not None else default
    except ValueError as error:
        raise ValueError(
            f"{name} must be a positive integer"
        ) from error

    if parsed <= 0:
        raise ValueError(f"{name} must be greater than zero")

    return parsed


def _nonempty_string_setting(name: str, default: str) -> str:
    value = os.getenv(name, default).strip()

    if not value:
        raise ValueError(f"{name} must not be empty")

    return value


def _bounded_int_setting(
    name: str,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    value = os.getenv(name)

    try:
        parsed = int(value) if value is not None else default
    except ValueError as error:
        raise ValueError(
            f"{name} must be an integer between {minimum} and {maximum}"
        ) from error

    if not minimum <= parsed <= maximum:
        raise ValueError(
            f"{name} must be between {minimum} and {maximum}"
        )

    return parsed


OLLAMA_DEFAULT_MODEL = _nonempty_string_setting(
    "OLLAMA_DEFAULT_MODEL", "qwen3"
)
OPENAI_DEFAULT_MODEL = _nonempty_string_setting(
    "OPENAI_DEFAULT_MODEL", "gpt-4.1-mini"
)
OPENROUTER_DEFAULT_MODEL = _nonempty_string_setting(
    "OPENROUTER_DEFAULT_MODEL", "openai/gpt-4o-mini"
)
GROQ_DEFAULT_MODEL = _nonempty_string_setting(
    "GROQ_DEFAULT_MODEL", "openai/gpt-oss-20b"
)
ANTHROPIC_DEFAULT_MODEL = _nonempty_string_setting(
    "ANTHROPIC_DEFAULT_MODEL", "claude-sonnet-4-5"
)
GEMINI_DEFAULT_MODEL = _nonempty_string_setting(
    "GEMINI_DEFAULT_MODEL", "gemini-3.5-flash-lite"
)

GEMINI_EMBEDDING_MODEL = _nonempty_string_setting(
    "GEMINI_EMBEDDING_MODEL", "gemini-embedding-2"
)
GEMINI_EMBEDDING_DIMENSIONS = _positive_int_setting(
    "GEMINI_EMBEDDING_DIMENSIONS", 768
)

MAX_TOOL_ROUNDS = _bounded_int_setting(
    "MAX_TOOL_ROUNDS", 10, 1, 50
)


OLLAMA_CHAT_CONNECT_TIMEOUT_SECONDS = _positive_float_setting(
    "OLLAMA_CHAT_CONNECT_TIMEOUT_SECONDS", 30.0
)
OLLAMA_CHAT_READ_TIMEOUT_SECONDS = _positive_float_setting(
    "OLLAMA_CHAT_READ_TIMEOUT_SECONDS", 1800.0
)
OLLAMA_CHAT_WRITE_TIMEOUT_SECONDS = _positive_float_setting(
    "OLLAMA_CHAT_WRITE_TIMEOUT_SECONDS", 30.0
)
OLLAMA_CHAT_POOL_TIMEOUT_SECONDS = _positive_float_setting(
    "OLLAMA_CHAT_POOL_TIMEOUT_SECONDS", 30.0
)

OLLAMA_DISCOVERY_CONNECT_TIMEOUT_SECONDS = _positive_float_setting(
    "OLLAMA_DISCOVERY_CONNECT_TIMEOUT_SECONDS", 5.0
)
OLLAMA_DISCOVERY_READ_TIMEOUT_SECONDS = _positive_float_setting(
    "OLLAMA_DISCOVERY_READ_TIMEOUT_SECONDS", 30.0
)
OLLAMA_DISCOVERY_WRITE_TIMEOUT_SECONDS = _positive_float_setting(
    "OLLAMA_DISCOVERY_WRITE_TIMEOUT_SECONDS", 5.0
)
OLLAMA_DISCOVERY_POOL_TIMEOUT_SECONDS = _positive_float_setting(
    "OLLAMA_DISCOVERY_POOL_TIMEOUT_SECONDS", 5.0
)

MCP_CONNECT_TIMEOUT_SECONDS = _positive_float_setting(
    "MCP_CONNECT_TIMEOUT_SECONDS", 30.0
)
MCP_READ_TIMEOUT_SECONDS = _positive_float_setting(
    "MCP_READ_TIMEOUT_SECONDS", 300.0
)

ANTHROPIC_MAX_TOKENS = _positive_int_setting(
    "ANTHROPIC_MAX_TOKENS", 4096
)


def get_github_mcp_url() -> str:
    value = os.getenv("GITHUB_MCP_URL")

    if not value:
        raise ValueError(
            "GITHUB_MCP_URL is not configured"
        )

    value = value.strip()

    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
    except ValueError as error:
        raise ValueError("Invalid GITHUB_MCP_URL") from error

    if (
        parsed.scheme != "https"
        or not hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or "\r" in value
        or "\n" in value
    ):
        raise ValueError(
            "GITHUB_MCP_URL must be a valid HTTPS URL "
            "without credentials, query parameters, or fragments"
        )

    return value


def get_gemini_embedding_api_key() -> str:
    value = os.getenv("GEMINI_EMBEDDING_API_KEY", "").strip()

    if not value:
        raise ValueError(
            "GEMINI_EMBEDDING_API_KEY is not configured"
        )

    return value
