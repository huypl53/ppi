"""What the providers share: keys, streamed requests, failures and tool arguments."""

import json
import math
import os
import re
import urllib.parse
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import suppress
from typing import Any, Literal

import httpx

from ppi._types import (
    APIKeyError,
    AssistantMessage,
    MessageEnd,
    SettingsError,
    TextContent,
    ThinkingContent,
    ToolCall,
)

type FailureKind = Literal["transient", "quota", "overflow", "key", "proxy", "refused"]

type Prepare = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]
"""Gets the body of a request, and returns the one to send."""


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
    overflow: bool
    """Whether it failed because the conversation is too long for the model."""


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
    "(?:go|free)usagelimiterror|monthly usage limit reached|insufficient_quota|"
    "available balance|out of budget|quota exceeded|"
    r"\"code\"\s*:\s*\"?1308(?![0-9])|"
    "reached (?:your monthly|today's) .*?(?:allowance|limit)|"
    # Pi looks for "billing" alone, but Groq links to its billing page when it limits the
    # rate.
    "billing.?(?:details|error|limit|hard)|plans? (?:and|&) billing|"
    # Not in pi's list: Anthropic, DeepSeek and OpenRouter.
    "credit balance is too low|insufficient.?(?:balance|credits)|"
    "exceeded your current quota",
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
RATE_LIMIT = re.compile(
    "rate.?limit|too many requests|rate increased too quickly", re.IGNORECASE
)
TRANSIENT = re.compile(
    "overloaded|server_busy|servers are currently busy|experiencing high demand|"
    "at capacity|admission ceiling|throttling error|"
    "(?<![a-z0-9])(?:429|500|502|503|504|520|524|525)(?![a-z0-9])|"
    "(?:service|provider).?(?:is.?)?(?:temporarily.?)?unavailable|"
    r"server.?error|internal.?error|\bapi_error\b|"
    "provider.?returned.?(?:an.?)?error|bad gateway|upstream|network.?error|"
    "connection.?(?:error|refused|lost|closed|reset|was closed)|"
    r"connection to the provider was reset|request to \S+ failed, reason:|"
    "other side closed|fetch failed|getaddrinfo|socket hang up|reset before headers|"
    "(?<![a-z0-9_])(?:econn(?:reset|aborted|refused)|etimedout|epipe)(?![a-z0-9_])|"
    "enotfound|eai_again|timed? out|timeout|terminated|"
    "websocket.?(?:closed|error|connection.?limit.?reached)|"
    "http/?2 (?:stream failed|request did not get a response)|stream was interrupted|"
    "stream disconnected|stream ended before|ended without|pending stream has been "
    "canceled|returned an empty response|stopped before completing the response|"
    "cut short after the reply had begun|ended the response before it was complete|"
    "reported a failure while generating the response|retry delay|"
    "retry your request|try your request again|repeat the request later|"
    "resource.?exhausted",
    re.IGNORECASE,
)
KEY_ERRORS = {"authentication_error", "permission_error", "invalid_api_key"}
REFUSALS = {"invalid_request_error", "not_found_error", "model_not_found"}
"""What the APIs call these errors. That counts more than words in the text."""
TRANSIENT_STATUSES = (408, 429, 500, 502, 503, 504, *range(520, 526), 529)
"""The last ones are Cloudflare's, and Anthropic's for being overloaded."""


PROXY_ADVICE = "Check the settings of your proxy, such as HTTPS_PROXY."

QUOTE_LENGTH = 1000
"""How many characters of a server's error are kept."""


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
            status = response.status_code
            try:
                text = response.text
            except Exception:  # noqa: BLE001, some charsets, such as base64, are no text
                text = response.content.decode(errors="replace")
            error = None
            try:
                error = response.json()["error"]
                detail = error["message"]
            except (ValueError, LookupError, TypeError, RecursionError):
                detail = text or response.reason_phrase
            kind = failure_kind(error, status, text)
            raise ProviderError(f"{provider} error {status}: ", detail, kind)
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


def failure_kind(
    error: object, status: int | None = None, body: str = ""
) -> FailureKind | None:
    """Judge an error of a server by its status and name, and then by its text.

    Pi only looks at the text, and so repeats a refused request that mentions a 500.
    """
    names: set[str] = set()
    if isinstance(error, dict):
        names = {str(error[name]) for name in ("type", "code") if error.get(name)}
        body = body or json.dumps(error)
        if codes := [name for name in names if re.fullmatch("[45][0-9]{2}", name)]:
            # OpenRouter and others put the status there.
            status = status or int(codes[0])
    # The names can come after a long text.
    text = " ".join([*names, (body or str(error))[:10_000]])
    is_named = bool(names & (KEY_ERRORS | REFUSALS))
    is_limited = (
        status == 429
        or any(map(RATE_LIMIT.search, names))
        or bool(RATE_LIMIT.search(text) and not is_named)
    )
    if status == 402 or QUOTA.search(text):
        return "quota"
    if status == 413 or (OVERFLOW.search(text) and not is_limited):
        return "overflow"
    if is_limited or status in TRANSIENT_STATUSES:
        return "transient"
    if status == 407:
        return "proxy"
    if status in (401, 403) or names & KEY_ERRORS:
        return "key"
    if is_named:
        return "refused"
    if status is None:
        return "transient" if TRANSIENT.search(text) else None
    return "refused" if 400 <= status < 500 else None


def stream_error(provider: str, error: object) -> ProviderError:
    """The error that a server sent instead of the rest of its reply."""
    detail = error.get("message") if isinstance(error, dict) else error
    return ProviderError(f"{provider} error: ", detail or error, failure_kind(error))


def is_overflow(error: Exception) -> bool:
    return isinstance(error, ProviderError) and error.kind == "overflow"


def is_transient(error: Exception) -> bool:
    """Whether the same request may succeed soon."""
    if isinstance(error, ProviderError):
        return error.kind == "transient"
    if isinstance(error, httpx.ProxyError) and re.match("4[0-9]{2}", str(error)):
        # Such as 407, if the proxy wants a login.
        return failure_kind("", int(str(error)[:3])) == "transient"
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
    idle: float | None = None,
) -> str:
    """`address` is what to check, or empty if ppi does not know the address.

    `idle` is `httpIdleTimeoutMs` in seconds, or None if it is off: a read timeout then
    says that the provider sent nothing for that long.
    """
    if isinstance(error, ProviderError):
        text = error.words + quote(error.quoted, key)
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
            case "proxy":
                advice = PROXY_ADVICE
            case "refused":
                advice = f"Check the model{address and f' and {address}'}."
            case _:
                return text
        return f"{text.rstrip().removesuffix('.')}. {advice}"
    if isinstance(error, httpx.HTTPError | httpx.InvalidURL):
        if isinstance(error, httpx.ReadTimeout) and idle is not None:
            return (
                f"{provider} sent nothing for {idle:g} seconds. The connection may have "
                "been lost without either side being told, such as after a sleep. If this "
                "model thinks for that long before it answers, raise httpIdleTimeoutMs in "
                "the settings."
            )
        detail = quote(error, key) or type(error).__name__
        if isinstance(error, httpx.ProxyError):
            return f"The request to {provider} failed: {detail}. {PROXY_ADVICE}"
        return (
            f"The request to {provider} failed: {detail}. "
            f"Check the network and {address}."
        )
    return (
        f"{provider} sent an unexpected response: {quote(repr(error), key)}. "
        f"Check that {address} is an {api}-compatible API."
    )


def quote(words: object, key: str) -> str:
    """What a server said, cut if it is long, because each attempt stores and shows it."""
    # The key first, so that no half of it can be left.
    text = without_key(str(words), key)
    more = len(text) - QUOTE_LENGTH
    return f"{text[:QUOTE_LENGTH]}... [{more:,} more characters]" if more > 0 else text


def without_key(text: str, key: str) -> str:
    """Some servers quote the key they reject, and sessions store the error."""
    if not key:
        return text
    # JSON and repr() put backslashes before some characters, and URLs encode them.
    forms = (key, urllib.parse.quote(key, safe=""))
    pattern = "|".join(r"\\*".join(map(re.escape, form)) for form in forms)
    return re.sub(pattern, "[API key]", text)


INCOMPLETE = "The call arrived incomplete"
"""How an error about a cut-off call starts, so the tool can tell it apart."""


def cut_off(error: ValueError | RecursionError, text: str) -> bool:
    """Whether a JSON error means that the arguments ended before their JSON did.

    Some servers of the chat completions API take a text in the arguments for the end
    of their own stream, and cut the call off there. The stream then still ends with
    `finish_reason: "stop"`, so only the shape of the error tells it: the text ends
    inside a string, or exactly where a value, a key, a colon or a comma was still to
    come, or at the start of a literal that it left unfinished. A mistake in the
    quotes ends the string early and names a later place.
    """
    if not isinstance(error, json.JSONDecodeError):
        return False
    if error.msg.startswith("Unterminated string"):
        return True
    rest = text[error.pos :].rstrip()
    if not rest:
        # The scanner stopped at the end of the text: a value, a key, a colon or a
        # comma was still to come. A mistake stops earlier, with text after it.
        return error.pos == len(text.rstrip())
    # Or it stopped at a literal that the cut left unfinished, like `tru`.
    return error.msg == "Expecting value" and any(
        literal.startswith(rest) and rest != literal
        for literal in ("true", "false", "null")
    )


def incomplete_arguments(text: str) -> str:
    """What the model reads if the server cut its call off."""
    return (
        f"{INCOMPLETE}: the arguments end before their JSON does. The quotes are "
        f"not the cause. The last characters that arrived are:\n{text[-80:]}\n\n"
        "Send a smaller call. If it stops at the same place again, the server may take "
        "the text that comes there for the end of its stream, such as the word DONE in "
        'square brackets right after "data: ". Then do not spell that text out, not even '
        'in your thinking, but let a command join its pieces, such as "data: [DO" and '
        '"NE]".\n\n'
        f"Received arguments:\n{text}"
    )


def arguments_text(arguments: object) -> str:
    """The JSON text of a tool call's arguments. Some servers send the object itself."""
    if isinstance(arguments, str):
        return arguments
    return json.dumps(arguments) if arguments else ""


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
        if cut_off(error, text):
            call["argumentsError"] = incomplete_arguments(text)
        else:
            call["argumentsError"] = f"{error}\n\nReceived arguments:\n{text}"
    return call


def is_cut_off(call: ToolCall) -> bool:
    """Whether the call's arguments ended before their JSON did."""
    return call.get("argumentsError", "").startswith(INCOMPLETE)


def _finite(number: str) -> float:
    # Python reads and writes NaN and Infinity, but pi cannot read a session with them.
    if not math.isfinite(value := float(number)):
        raise ValueError(f"{number} is not a number that JSON can hold")
    return value


def with_block(
    message: AssistantMessage,
    position: int,
    block: TextContent | ThinkingContent | ToolCall,
) -> AssistantMessage:
    # Replace, never mutate: subscribers may keep earlier messages.
    content = list(message["content"])
    content[position : position + 1] = [block]
    return {**message, "content": content}
