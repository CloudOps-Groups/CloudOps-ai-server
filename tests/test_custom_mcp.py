import pytest

from app.tools.custom_mcp import (
    build_custom_mcp_headers,
    get_custom_mcp_config,
    normalize_mcp_url,
)


def test_build_bearer_headers_for_grafana_style_connector():
    headers = build_custom_mcp_headers(
        {
            "auth_type": "bearer",
            "auth_config": {},
            "credentials": {"access_token": "grafana-token"},
        }
    )

    assert headers == {"Authorization": "Bearer grafana-token"}


def test_build_custom_header_for_sentry_style_connector():
    headers = build_custom_mcp_headers(
        {
            "auth_type": "custom_header",
            "auth_config": {
                "headerName": "Authorization",
                "valuePrefix": "Sentry-Bearer ",
            },
            "credentials": {"header_value": "sentry-token"},
        }
    )

    assert headers == {"Authorization": "Sentry-Bearer sentry-token"}


def test_build_basic_auth_headers():
    headers = build_custom_mcp_headers(
        {
            "auth_type": "basic",
            "auth_config": {},
            "credentials": {"username": "admin", "password": "secret"},
        }
    )

    assert headers["Authorization"].startswith("Basic ")


def test_normalize_mcp_url_rejects_invalid_urls():
    assert normalize_mcp_url("https://mcp.example.com/mcp") == "https://mcp.example.com/mcp"

    with pytest.raises(ValueError):
        normalize_mcp_url("ftp://mcp.example.com/mcp")


def test_get_custom_mcp_config_detects_custom_connectors():
    config = {
        "__custom_mcp__": True,
        "name": "Grafana",
        "mcp_url": "https://grafana.example.com/mcp",
        "auth_type": "bearer",
        "auth_config": {},
        "credentials": {"access_token": "token"},
    }

    assert get_custom_mcp_config({"custom_1": config}, "custom_1") == config
    assert get_custom_mcp_config({"github": {"token": "x"}}, "github") is None
