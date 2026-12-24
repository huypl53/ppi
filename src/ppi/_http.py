"""API keys, and streamed requests with their failures.

shortcut: the Anthropic provider still has its own copy of `events` and `explain`, use
these there once the tool loop (ticket 4) is merged.
"""

import json
import os
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from ppi._types import APIKeyError


class ProviderError(Exception):
    pass


FAILURES = (
    ProviderError,
    httpx.HTTPError,
    httpx.InvalidURL,
    ValueError,
    LookupError,
    TypeError,
    AttributeError,
)
"""What a request can raise. Pass it to `explain`."""


def api_key(provider: str, variable: str) -> str:
    key = os.environ.get(variable, "").strip()
    if not key:
        raise APIKeyError(
            f"No API key found for {provider}. Set the {variable} environment variable."
        )
    # The HTTP library would quote an invalid key in its own error message.
    if not (key.isascii() and key.isprintable()):
        raise APIKeyError(
            f"{variable} contains a line break or another character that no "
            "API key has. Copy the key again."
        )
    return key


async def events(
    client: httpx.AsyncClient,
    provider: str,
    key: str,
    url: str,
    headers: dict[str, str],
    request: dict[str, object],
) -> AsyncGenerator[dict[str, Any]]:
    """Send a request and yield the data of each server-sent event."""
    body = json.dumps(request, ensure_ascii=False)
    # As in pi, half a surrogate pair is left out, because it cannot be sent.
    body = body.encode("utf-16", "surrogatepass").decode("utf-16", "ignore")
    async with client.stream(
        "POST",
        url,
        headers={**headers, "content-type": "application/json"},
        content=body.encode(),
    ) as response:
        if response.status_code != 200:
            await response.aread()
            try:
                detail = response.json()["error"]["message"]
            except (ValueError, LookupError, TypeError):
                text = without_key(response.text, key)
                detail = text[:500] or response.reason_phrase
            raise ProviderError(f"{provider} error {response.status_code}: {detail}")
        # Not aiter_lines(): it also splits at characters such as U+2028, which
        # may appear unescaped inside the JSON.
        buffer = b""
        async for chunk in response.aiter_bytes():
            *lines, buffer = (buffer + chunk).split(b"\n")
            for line in lines:
                data = line.removeprefix(b"data:").strip()
                if line.startswith(b"data:") and data != b"[DONE]":
                    yield json.loads(data)


def explain(error: Exception, provider: str, address: str, key: str) -> str:
    if isinstance(error, ProviderError):
        failure = str(error)
    elif isinstance(error, httpx.HTTPError | httpx.InvalidURL):
        detail = str(error) or type(error).__name__
        failure = (
            f"The request to {provider} failed: {detail}. "
            f"Check the network and {address}."
        )
    else:
        failure = (
            f"{provider} sent an unexpected response: {error!r}. "
            f"Check that {address} is an OpenAI-compatible API."
        )
    return without_key(failure, key)


def without_key(text: str, key: str) -> str:
    """Some servers quote the key they reject, and sessions store the error."""
    return text.replace(key, "[API key]") if key else text
