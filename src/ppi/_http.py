"""What the providers share: keys, streamed requests, failures and tool arguments."""

import json
import math
import os
import re
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import suppress
from typing import Any

import httpx

from ppi._types import APIKeyError, SettingsError, ToolCall

type Prepare = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]
"""Gets the body of a request, and returns the one to send."""


class ProviderError(Exception):
    """`words` are ours. `quoted` comes from the server, and may hold the key."""

    def __init__(self, words: str, quoted: object = "") -> None:
        super().__init__(words)
        self.words = words
        self.quoted = quoted


FAILURES = (
    ProviderError,
    httpx.HTTPError,
    httpx.InvalidURL,
    ValueError,
    LookupError,
    TypeError,
    AttributeError,
    OverflowError,
    RecursionError,
)
"""What a request can raise. Pass it to `explain`."""


ABORTED = "This operation was aborted"
"""The error message of an aborted answer, the same as in pi."""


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
    request: dict[str, Any],
    prepare: Prepare,
) -> AsyncGenerator[dict[str, Any]]:
    """Send a request and yield the data of each server-sent event."""
    body = json.dumps(await prepare(request), ensure_ascii=False)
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
            except (ValueError, LookupError, TypeError, RecursionError):
                text = without_key(response.text, key)
                detail = text[:500] or response.reason_phrase
            raise ProviderError(f"{provider} error {response.status_code}: ", detail)
        async for event in read_events(response):
            yield event


async def read_events(response: httpx.Response) -> AsyncGenerator[dict[str, Any]]:
    """Yield the data of each server-sent event, which every API sends as an object."""
    # Not aiter_lines(): it also splits at characters such as U+2028, which may appear
    # unescaped inside the JSON.
    is_stream, is_empty = False, True
    buffer = b""
    async for chunk in response.aiter_bytes():
        *lines, buffer = (buffer + chunk).split(b"\n")
        for line in lines:
            is_empty = is_empty and not line.strip()
            is_stream = is_stream or line.startswith(EVENT_FIELDS)
            if (event := _data(line)) is not None:
                yield event
    is_empty = is_empty and not buffer.strip()
    if not (is_empty or is_stream or buffer.startswith(EVENT_FIELDS)):
        raise ValueError("it is not a stream of events")
    # The last line may lack its line break. If it is cut off, the reply is too, which
    # the caller reports.
    with suppress(ValueError):
        if (event := _data(buffer)) is not None:
            yield event


EVENT_FIELDS = (b"data:", b"event:", b"id:", b"retry:", b":")


def _data(line: bytes) -> dict[str, Any] | None:
    data = line.removeprefix(b"data:").strip()
    if not line.startswith(b"data:") or data == b"[DONE]":
        return None
    event = json.loads(data)
    # As in pi, anything else, such as null, is skipped.
    return event if isinstance(event, dict) else None


def check_address(address: str, setting: str) -> None:
    """Refuse an address that cannot work, without quoting it: it may hold a password.

    A login in it would also replace the API key.
    """
    if "@" in address:
        raise SettingsError(
            f"{setting} must not contain a login or an @. Use an API key instead."
        )
    try:
        url = httpx.URL(address)
        valid = url.scheme in ("http", "https") and url.host
        valid = valid and (url.port or 0) < 65536 and not re.search("[?#]", address)
    except httpx.InvalidURL:
        valid = False
    if not valid:
        raise SettingsError(
            f"{setting} must be an address such as http://localhost:11434/v1, without "
            "a query."
        )


def explain(error: Exception, provider: str, api: str, address: str, key: str) -> str:
    if isinstance(error, ProviderError):
        return error.words + without_key(str(error.quoted), key)
    if isinstance(error, httpx.HTTPError | httpx.InvalidURL):
        detail = without_key(str(error), key) or type(error).__name__
        return (
            f"The request to {provider} failed: {detail}. "
            f"Check the network and {address}."
        )
    return (
        f"{provider} sent an unexpected response: {without_key(repr(error), key)}. "
        f"Check that {address} is an {api}-compatible API."
    )


def without_key(text: str, key: str) -> str:
    """Some servers quote the key they reject, and sessions store the error."""
    # JSON and repr() put backslashes before some characters.
    pattern = r"\\*".join(map(re.escape, key))
    return re.sub(pattern, "[API key]", text) if key else text


def with_arguments(call: ToolCall, text: str) -> ToolCall:
    """Give a tool call the arguments that the model sent as JSON text."""
    if not text.strip():
        return call
    call = {**call, "arguments": {}}
    try:
        arguments = json.loads(
            text, strict=False, parse_float=_finite, parse_constant=_finite
        )
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")
        # The session and later requests hold them some levels deeper, and must be able to.
        nested: object = arguments
        for _ in range(50):
            nested = [nested]
        json.dumps(nested)
        call["arguments"] = arguments
    except (ValueError, RecursionError) as error:
        call["argumentsError"] = f"{error}\n\nReceived arguments:\n{text}"
    return call


def _finite(number: str) -> float:
    # Python reads and writes NaN and Infinity, but pi cannot read a session with them.
    if not math.isfinite(value := float(number)):
        raise ValueError(f"{number} is not a number that JSON can hold")
    return value
