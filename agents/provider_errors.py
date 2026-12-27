"""Credential-free classification of provider exceptions for run audits."""

from __future__ import annotations

from typing import Any

import requests


def provider_exception_details(exc: BaseException) -> dict[str, Any]:
    """Return safe exception types/categories without exception messages or URLs."""
    chain: list[str] = []
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen and len(chain) < 8:
        seen.add(id(current))
        chain.append(type(current).__name__)
        current = current.__cause__ or current.__context__

    classes = set(chain)
    if "ProxyError" in classes:
        category = "NETWORK_PROXY"
    elif "SSLError" in classes:
        category = "TLS_OR_CERTIFICATE"
    elif classes & {"ConnectTimeout", "ReadTimeout", "Timeout"}:
        category = "NETWORK_TIMEOUT"
    elif "ConnectionError" in classes or classes & {"NewConnectionError", "NameResolutionError", "gaierror"}:
        category = "NETWORK_CONNECTION"
    elif "HTTPError" in classes:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        category = "PROVIDER_RATE_LIMIT" if status == 429 else (
            "HTTP_AUTH_OR_POLICY" if status in {401, 403} else "HTTP_RESPONSE_ERROR"
        )
    elif isinstance(exc, (ValueError, TypeError)):
        category = "INVALID_RESPONSE"
    elif isinstance(exc, requests.RequestException):
        category = "REQUEST_ERROR"
    else:
        category = "APPLICATION_ERROR"
    return {
        "category": category,
        "exception_chain": chain,
        "http_status": getattr(getattr(exc, "response", None), "status_code", None),
    }
