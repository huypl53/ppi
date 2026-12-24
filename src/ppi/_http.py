"""What the providers share: keys, streamed requests, failures and tool arguments."""

import json
import math
import os
import re
from collections.abc import AsyncGenerator
from contextlib import suppress
from typing import Any, Literal

import httpx

from ppi._types import APIKeyError, MessageEnd, SettingsError, ToolCall

type FailureKind = Literal["transient", "quota", "overflow", "key", "refused"]


class ProviderError(Exception):
    """`words` are ours. `quoted` comes from the server, and may hold the key."""

    def __init__(
        self, words: str, quoted: object = "", kind: FailureKind | None = None
    ) -> None:
        super().__init__(words)
        self.words = words
        self.quoted = quoted
        self.kind = kind


class ReplyEnd(MessageEnd):
    """How a provider ends a reply."""

    transient: bool
    """Whether it failed in a way that may be over soon."""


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


# What pi 1.11.0 looks for, as far as it applies to our providers. The first two are never
# retried.
QUOTA = re.compile(
    "insufficient.?(?:quota|balance|credits)|out of budget|quota exceeded|"
    "exceeded your current quota|usage.?limit|available balance|credit balance|"
    # Not only the word, because Groq links to its billing page when it limits the rate.
    "billing.?(?:details|error|limit|hard)|plans? (?:and|&) billing",
    re.IGNORECASE,
)
OVERFLOW = re.compile(
    r"prompt (?:is )?too long|prompt exceeds max length|\brequest_too_large\b|"
    r"input is too long|exceeds the context window|context window exceed|"
    r"maximum context length|maximum prompt length|maximum allowed input length|"
    r"input token count.*exceeds the maximum|reduce the length of the messages|"
    r"longer than the model'?s context length|greater than the context length|"
    r"exceeds the available context size|exceeded model token limit|"
    r"configured context size is|range of input length should be|"
    r"context[_ ](?:window|length)[_ ]exceeded|too many tokens|token limit exceeded",
    re.IGNORECASE,
)
RATE_LIMIT = re.compile("rate.?limit|too many requests", re.IGNORECASE)
TRANSIENT = re.compile(
    "overloaded|server_busy|servers are currently busy|experiencing high demand|"
    "at capacity|rate.?limit|too many requests|temporarily.?unavailable|"
    r"service.?(?:is.?)?unavailable|server.?error|internal.?error|\bapi_error\b|"
    "provider.?returned.?(?:an.?)?error|bad gateway|upstream|network.?error|"
    "connection.?(?:error|refused|lost|closed|reset)|timed? out|timeout|terminated|"
    "stream was interrupted|stream disconnected|resource.?exhausted|"
    "retry your request|try your request again|repeat the request later",
    re.IGNORECASE,
)
TRANSIENT_STATUSES = (408, 429, 500, 502, 503, 504, *range(520, 526), 529)
"""The last ones are Cloudflare's, and Anthropic's for being overloaded."""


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
            kind = failure_kind(response.text, response.status_code)
            try:
                detail = response.json()["error"]["message"]
            except (ValueError, LookupError, TypeError, RecursionError):
                text = without_key(response.text, key)
                detail = text[:500] or response.reason_phrase
            raise ProviderError(
                f"{provider} error {response.status_code}: ", detail, kind
            )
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


def failure_kind(error: object, status: int | None = None) -> FailureKind | None:
    """Judge an error of a server by its status, or by its text within a stream.

    Pi only looks at the text, and so repeats a refused request that mentions a 500.
    """
    if isinstance(error, dict) and re.fullmatch("[45][0-9]{2}", str(error.get("code"))):
        # OpenRouter and others put the status there.
        status = int(error["code"])
    text = str(error)[:10_000]
    if status == 402 or QUOTA.search(text):
        return "quota"
    is_limited = status == 429 or RATE_LIMIT.search(text)
    if status == 413 or (OVERFLOW.search(text) and not is_limited):
        return "overflow"
    if status is None:
        return "transient" if TRANSIENT.search(text) else None
    if status in TRANSIENT_STATUSES:
        return "transient"
    if status in (401, 403):
        return "key"
    return "refused" if 400 <= status < 500 else None


def is_transient(error: Exception) -> bool:
    """Whether the same request may succeed soon."""
    if isinstance(error, ProviderError):
        return error.kind == "transient"
    return isinstance(
        error,
        httpx.TimeoutException
        | httpx.NetworkError
        | httpx.RemoteProtocolError
        | httpx.ProxyError,
    ) and "CERTIFICATE_VERIFY_FAILED" not in str(error)


def explain(
    error: Exception,
    provider: str,
    api: str,
    address: str,
    key: str,
    key_variable: str | None,
) -> str:
    if isinstance(error, ProviderError):
        text = error.words + without_key(str(error.quoted), key)
        match error.kind:
            case "quota":
                advice = (
                    "Check the plan and billing of your account, or choose another "
                    "model."
                )
            case "overflow":
                advice = (
                    "The conversation is too long for this model. Start a new one, or "
                    "choose a model with a larger context window."
                )
            case "key" if key_variable:
                advice = (
                    f"Check the key in {key_variable}, and what it may be used for."
                )
            case "key":
                advice = (
                    "Name the variable with its key in "
                    f"{address.removesuffix('baseUrl')}apiKey."
                )
            case "refused":
                advice = f"Check the model and {address}."
            case _:
                return text
        return f"{text.rstrip().removesuffix('.')}. {advice}"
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
