"""Provider adapters for LLM APIs.

All adapters implement the BaseProvider interface.
For V1, OpenAICompatibleProvider handles any standard OpenAI-compatible
chat completion endpoint (OpenAI, Groq, Mistral, local vLLM, etc.).
"""

from __future__ import annotations

import math
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from datetime import UTC
from email.utils import parsedate_to_datetime

import httpx
from pydantic import BaseModel

from modelmeter.config import ProviderConfig

_ERROR_DETAIL_CHARS = 200
# Replies that usually mean a transient server problem, retried with max_retries.
_RETRYABLE_STATUSES = frozenset({500, 502, 503, 504})
# Redirects are never followed (that could send the API key to another host).
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_BACKOFF_BASE_SECONDS = 0.5
_BACKOFF_MAX_SECONDS = 8.0


class ProviderResponse(BaseModel):
    """Raw response returned by a provider adapter."""

    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class BaseProvider(ABC):
    """Abstract interface for LLM provider adapters."""

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config

    @abstractmethod
    def execute(self, prompt: str) -> ProviderResponse:
        """Send a prompt and return the parsed response."""
        raise NotImplementedError


def _completion_text(data: object, provider_name: str) -> str:
    """Return the first choice's text or raise if the reply has no completion."""
    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        detail = ""
        if isinstance(data, dict) and isinstance(data.get("error"), dict):
            detail = f": {data['error'].get('message', data['error'])}"
        raise ValueError(f"Provider {provider_name!r} returned no completion{detail}")
    message = choices[0].get("message") or {}
    if not isinstance(message, dict):
        raise ValueError(f"Provider {provider_name!r} returned a malformed message")
    content = message.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # Some servers return typed parts: [{"type": "text", "text": "..."}].
        return "".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    raise ValueError(
        f"Provider {provider_name!r} returned unsupported message content "
        f"of type {type(content).__name__}"
    )


def _http_error(resp: httpx.Response, provider_name: str) -> httpx.HTTPStatusError:
    """An ``HTTPStatusError`` that carries the server's own explanation."""
    detail = ""
    try:
        body = resp.json()
    except ValueError:
        body = None
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict) and error.get("message"):
        detail = str(error["message"])
    elif isinstance(error, str) and error:
        detail = error
    else:
        detail = resp.text.strip()
    detail = " ".join(detail.split())[:_ERROR_DETAIL_CHARS]
    message = f"Provider {provider_name!r} returned HTTP {resp.status_code}"
    return httpx.HTTPStatusError(
        f"{message}: {detail}" if detail else message,
        request=resp.request,
        response=resp,
    )


def _redirect_error(resp: httpx.Response, provider_name: str) -> httpx.HTTPStatusError:
    """An ``HTTPStatusError`` for a redirect, which is never followed.

    Following it could send the API key to another host, so the reply is a
    failure that points the user at ``base_url`` instead.
    """
    message = f"Provider {provider_name!r} returned HTTP {resp.status_code} redirect"
    location = " ".join(resp.headers.get("Location", "").split())[:_ERROR_DETAIL_CHARS]
    if location:
        message = f"{message} to {location}; update base_url"
    return httpx.HTTPStatusError(message, request=resp.request, response=resp)


def _token_count(usage: object, key: str) -> int:
    """Return a usage counter, or 0 when it is missing, null or not a count."""
    value = usage.get(key) if isinstance(usage, dict) else None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _retry_delay(retry_after: str | None) -> float:
    """Parse Retry-After seconds or an HTTP date, defaulting to one second."""
    if retry_after is None:
        return 1.0
    try:
        delay = float(retry_after)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(retry_after)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=UTC)
            delay = max(0.0, retry_at.timestamp() - time.time())
        except (ValueError, TypeError, OverflowError, OSError):
            return 1.0
    return delay if math.isfinite(delay) and delay >= 0 else 1.0


def read_api_key(env_name: str, provider_name: str) -> str:
    """Return the API key in ``env_name`` without surrounding whitespace.

    Raises ``ValueError`` (never echoing the key) when the variable is unset or
    blank, or when the key still holds whitespace or control characters that
    cannot go into an HTTP header.
    """
    api_key = (os.environ.get(env_name) or "").strip()
    if not api_key:
        raise ValueError(
            f"Missing environment variable {env_name!r} for provider {provider_name!r}"
        )
    if any(ch.isspace() or not ch.isprintable() for ch in api_key):
        raise ValueError(
            f"Environment variable {env_name!r} for provider {provider_name!r} "
            "contains whitespace or control characters and is not a valid API key"
        )
    return api_key


def _backoff_delay(attempt: int) -> float:
    """Exponential backoff before retry number ``attempt`` (0-based), capped."""
    return min(_BACKOFF_BASE_SECONDS * 2.0**attempt, _BACKOFF_MAX_SECONDS)


def _post_with_retries(
    client: httpx.Client,
    url: str,
    payload: Mapping[str, object],
    headers: Mapping[str, str],
    max_retries: int,
) -> tuple[httpx.Response, float]:
    """POST, retrying 5xx replies and connection errors up to ``max_retries`` times.

    Timeouts are not retried: a slow provider is a result, not a glitch. The last
    reply (or error) is returned (or raised) once the retries are used up. The
    second value is when the returned attempt started, so latency excludes the
    failed attempts and the backoff before it.
    """
    for attempt in range(max_retries + 1):
        last_attempt = attempt == max_retries
        started = time.perf_counter()
        try:
            resp = client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException:
            raise
        except httpx.TransportError:
            if last_attempt:
                raise
        else:
            if last_attempt or resp.status_code not in _RETRYABLE_STATUSES:
                return resp, started
        time.sleep(_backoff_delay(attempt))
    raise AssertionError("unreachable")  # pragma: no cover


class OpenAICompatibleProvider(BaseProvider):
    """Adapter for standard OpenAI /v1/chat/completions endpoints."""

    def execute(self, prompt: str) -> ProviderResponse:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key_env is not None:
            api_key = read_api_key(self.config.api_key_env, self.config.name)
            headers["Authorization"] = f"Bearer {api_key}"

        url = self.config.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.config.model,
            "messages": [{"role": "user", "content": prompt}],
        }

        with httpx.Client(timeout=self.config.timeout_seconds) as client:
            resp, start_time = _post_with_retries(
                client, url, payload, headers, self.config.max_retries
            )
            if resp.status_code == 429:
                delay = _retry_delay(resp.headers.get("Retry-After"))
                # Do not retry earlier than requested or block on a long cooldown.
                if delay <= 30.0:
                    time.sleep(delay)
                    # Latency covers the request that produced the reply, not the
                    # rejected attempt or the cooldown before it.
                    start_time = time.perf_counter()
                    resp = client.post(url, json=payload, headers=headers)
            if resp.status_code in _REDIRECT_STATUSES:
                raise _redirect_error(resp, self.config.name)
            if resp.is_error:
                raise _http_error(resp, self.config.name)
            try:
                data = resp.json()
            except ValueError:
                raise ValueError(
                    f"Provider {self.config.name!r} returned a non-JSON reply"
                ) from None
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        content = _completion_text(data, self.config.name)

        usage = data.get("usage")

        return ProviderResponse(
            text=content.strip(),
            input_tokens=_token_count(usage, "prompt_tokens"),
            output_tokens=_token_count(usage, "completion_tokens"),
            latency_ms=round(latency_ms, 2),
        )


def get_provider_adapter(config: ProviderConfig) -> BaseProvider:
    """Factory for instantiating provider adapters from config."""
    if config.kind == "openai-compatible":
        return OpenAICompatibleProvider(config)
    raise ValueError(f"Unsupported provider kind: {config.kind}")
