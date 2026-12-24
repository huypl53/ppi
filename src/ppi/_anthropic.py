"""Anthropic Messages API, streamed over plain HTTP."""

import json
import os
import time
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any, Literal

import httpx

from ppi._types import (
    APIKeyError,
    AssistantMessage,
    Message,
    MessageEnd,
    MessageStart,
    MessageUpdate,
    TextContent,
    ThinkingContent,
    Usage,
)

# shortcut: one output limit that every current model accepts, replace it when
# the model table (ticket 08) knows each model's own limit.
MAX_TOKENS = 32_000


class _ProviderError(Exception):
    pass


def api_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise APIKeyError(
            "No API key found for Anthropic. Set the ANTHROPIC_API_KEY "
            "environment variable."
        )
    # The HTTP library would quote an invalid key in its own error message.
    if not (key.isascii() and key.isprintable()):
        raise APIKeyError(
            "ANTHROPIC_API_KEY contains a line break or another character that no "
            "API key has. Copy the key again."
        )
    return key


async def stream(
    client: httpx.AsyncClient, key: str, model: str, messages: list[Message]
) -> AsyncGenerator[MessageStart | MessageUpdate | MessageEnd]:
    """Stream one reply. As in pi, a failure ends it with an "error" message."""
    message: AssistantMessage = {
        "role": "assistant",
        "content": [],
        "api": "anthropic-messages",
        "provider": "anthropic",
        "model": model,
        "usage": _usage({}),
        "stopReason": "pending",
        "timestamp": time.time_ns() // 1_000_000,
    }
    started = False
    failure = None
    try:
        usage: dict[str, int | None] = {}
        open_index = None
        async with aclosing(_events(client, key, model, messages)) as events:
            # Read past message_stop to the end, so that the connection is reused.
            async for event in events:
                kind = event["type"]
                if kind == "message_start":
                    usage |= event["message"].get("usage") or {}
                    message = {
                        **message,
                        "responseId": event["message"]["id"],
                        "usage": _usage(usage),
                    }
                    started = True
                    yield {"type": "message_start", "message": message}
                elif kind == "content_block_start":
                    block = _from_anthropic(event["content_block"])
                    open_index = event["index"] if block else None
                    if block:
                        message = {**message, "content": [*message["content"], block]}
                elif kind == "content_block_delta" and event["index"] == open_index:
                    # Replace, never mutate: subscribers may keep earlier messages.
                    *done, block = message["content"]
                    delta = event["delta"]
                    message = {**message, "content": [*done, _extend(block, delta)]}
                    if delta["type"] == "text_delta":
                        yield {
                            "type": "message_update",
                            "message": message,
                            "assistantMessageEvent": {
                                "type": "text_delta",
                                "contentIndex": len(done),
                                "delta": delta["text"],
                            },
                        }
                elif kind == "message_delta":
                    # Counts are cumulative, and null where nothing new is known.
                    for name, count in (event.get("usage") or {}).items():
                        if count is not None:
                            usage[name] = count
                    message = {**message, "usage": _usage(usage)}
                    if event["delta"].get("stop_reason"):
                        reason = _stop_reason(event["delta"])
                        message = {**message, "stopReason": reason}
                elif kind == "error":
                    raise _ProviderError(
                        f"Anthropic error: {event['error']['message']}"
                    )
        if message["stopReason"] == "pending":
            raise _ProviderError(
                "The Anthropic stream ended before the reply did. Try again."
            )
    except _ProviderError as error:
        failure = str(error)
    except (httpx.HTTPError, httpx.InvalidURL) as error:
        detail = str(error) or type(error).__name__
        failure = (
            f"The request to Anthropic failed: {detail}. "
            "Check the network and ANTHROPIC_BASE_URL."
        )
    except (ValueError, LookupError, TypeError, AttributeError) as error:
        failure = (
            f"Anthropic sent an unexpected response: {error!r}. "
            "Check that ANTHROPIC_BASE_URL is an Anthropic-compatible API."
        )
    if failure:
        message = {**message, "stopReason": "error", "errorMessage": failure}
    if not started:
        yield {"type": "message_start", "message": message}
    yield {"type": "message_end", "message": message}


async def _events(
    client: httpx.AsyncClient, key: str, model: str, messages: list[Message]
) -> AsyncGenerator[dict[str, Any]]:
    system = [
        section
        for message in messages
        if message["role"] == "system"
        for section in message["sections"].values()
    ]
    body = json.dumps(
        {
            "model": model,
            "max_tokens": MAX_TOKENS,
            "stream": True,
            "system": "\n\n".join(system),
            "messages": _to_anthropic(messages),
        },
        ensure_ascii=False,
    )
    # As in pi, half a surrogate pair is left out, because it cannot be sent.
    body = body.encode("utf-16", "surrogatepass").decode("utf-16", "ignore")
    base_url = os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com"
    async with client.stream(
        "POST",
        f"{base_url.rstrip('/')}/v1/messages",
        headers={
            "x-api-key": key,
            "anthropic-version": "2026-10-21",
            "content-type": "application/json",
        },
        content=body.encode(),
    ) as response:
        if response.status_code != 200:
            await response.aread()
            try:
                detail = response.json()["error"]["message"]
            except (ValueError, LookupError, TypeError):
                detail = response.text[:500] or response.reason_phrase
            raise _ProviderError(f"Anthropic error {response.status_code}: {detail}")
        # Not aiter_lines(): it also splits at characters such as U+2028, which
        # may appear unescaped inside the JSON.
        buffer = b""
        async for chunk in response.aiter_bytes():
            *lines, buffer = (buffer + chunk).split(b"\n")
            for line in lines:
                if line.startswith(b"data:"):
                    yield json.loads(line.removeprefix(b"data:"))


def _stop_reason(delta: dict[str, Any]) -> Literal["stop", "length"]:
    match delta["stop_reason"]:
        case "end_turn" | "stop_sequence" | "pause_turn":
            return "stop"
        case "max_tokens":
            return "length"
        case "refusal":
            details = delta.get("stop_details") or {}
            raise _ProviderError(
                details.get("explanation")
                or "The model refused to complete the request."
            )
        case reason:
            raise _ProviderError(f"Unhandled stop reason: {reason}")


def _extend(
    block: TextContent | ThinkingContent, delta: dict[str, Any]
) -> TextContent | ThinkingContent:
    if block["type"] == "text":
        if delta["type"] == "text_delta":
            return {"type": "text", "text": block["text"] + delta["text"]}
    elif delta["type"] == "thinking_delta":
        return {**block, "thinking": block["thinking"] + delta["thinking"]}
    elif delta["type"] == "signature_delta":
        return {**block, "thinkingSignature": delta["signature"]}
    return block


def _from_anthropic(block: dict[str, Any]) -> TextContent | ThinkingContent | None:
    match block["type"]:
        case "text":
            return {"type": "text", "text": block["text"]}
        case "thinking":
            return {"type": "thinking", "thinking": block["thinking"]}
        case "redacted_thinking":
            return {
                "type": "thinking",
                "thinking": "[Reasoning redacted]",
                "thinkingSignature": block["data"],
                "redacted": True,
            }
    return None


def _to_anthropic(messages: list[Message]) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for message in messages:
        if message["role"] == "system":
            continue
        if message["role"] == "assistant" and message["stopReason"] == "error":
            continue
        # The API rejects empty text, messages without content and unsigned thinking.
        content = []
        for block in message["content"]:
            if block["type"] == "text":
                if block["text"].strip():
                    content.append({"type": "text", "text": block["text"]})
            elif signature := block.get("thinkingSignature"):
                content.append(
                    {"type": "redacted_thinking", "data": signature}
                    if block.get("redacted")
                    else {
                        "type": "thinking",
                        "thinking": block["thinking"],
                        "signature": signature,
                    }
                )
        if content:
            result.append({"role": message["role"], "content": content})
    return result


def _usage(raw: dict[str, int | None]) -> Usage:
    input_ = raw.get("input_tokens") or 0
    output = raw.get("output_tokens") or 0
    cache_read = raw.get("cache_read_input_tokens") or 0
    cache_write = raw.get("cache_creation_input_tokens") or 0
    return {
        "input": input_,
        "output": output,
        "cacheRead": cache_read,
        "cacheWrite": cache_write,
        "totalTokens": input_ + output + cache_read + cache_write,
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0},
    }
