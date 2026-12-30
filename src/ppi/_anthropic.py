"""Anthropic Messages API, streamed over plain HTTP."""

import asyncio
import os
import time
from collections.abc import AsyncGenerator, Mapping
from contextlib import aclosing
from typing import Any, Literal

import httpx

from ppi._http import (
    ABORTED,
    FAILURES,
    Prepare,
    ProviderError,
    ReplyEnd,
    arguments_text,
    check_address,
    events,
    explain,
    is_overflow,
    is_transient,
    stream_error,
    with_arguments,
    with_block,
)
from ppi._models import (
    Model,
    cost,
    count,
    fields,
    images_in,
    joined_text,
    output_limit,
    with_note,
)
from ppi._types import (
    AssistantMessage,
    Content,
    ImageContent,
    Message,
    MessageStart,
    MessageUpdate,
    TextContent,
    ThinkingContent,
    ThinkingLevel,
    ToolCall,
    Usage,
)

# The API needs a limit. Every current model accepts this one, so it is used for a
# model whose own limit is not known.
MAX_TOKENS = 32_000


async def stream(
    client: httpx.AsyncClient,
    key: str,
    model: Model,
    level: ThinkingLevel,
    messages: list[Message],
    prepare: Prepare,
    size: int | None = None,
) -> AsyncGenerator[MessageStart | MessageUpdate | ReplyEnd]:
    """Stream one reply. As in pi, a failure ends it with an "error" message.

    Cancelling it ends it with an "aborted" message, which holds the reply so far.
    """
    message: AssistantMessage = {
        "role": "assistant",
        "content": [],
        "api": "anthropic-messages",
        "provider": model.provider,
        "model": model.id,
        "usage": _usage({}, model),
        "stopReason": "pending",
        "timestamp": time.time_ns() // 1_000_000,
    }
    started = transient = overflow = is_complete = False
    positions: dict[object, int] = {}
    """Where the content has each block that is open. There can be several."""
    tool_input: dict[int, list[str]] = {}
    """The JSON text of each open tool call, by its position in the content."""
    try:
        usage: dict[str, int] = {}
        async with aclosing(
            _events(client, key, model, level, messages, prepare, size)
        ) as replies:
            # Read past message_stop to the end, so that the connection is reused.
            async for event in replies:
                kind = event["type"]
                if kind == "message_start":
                    usage |= _counts(event["message"].get("usage"))
                    message = {
                        **message,
                        "responseId": event["message"]["id"],
                        "usage": _usage(usage, model),
                    }
                    if (event["message"].get("model") or model.id) != model.id:
                        answered = event["message"]["model"]
                        message = {**message, "responseModel": answered}
                    started = True
                    yield {"type": "message_start", "message": message}
                elif kind == "content_block_start":
                    block = _from_anthropic(event["content_block"])
                    positions.pop(event["index"], None)
                    if block:
                        position = positions[event["index"]] = len(message["content"])
                        if block["type"] == "toolCall":
                            given = event["content_block"].get("input")
                            block = with_arguments(block, arguments_text(given))
                        message = with_block(message, position, block)
                elif kind == "content_block_delta" and event["index"] in positions:
                    position = positions[event["index"]]
                    block = message["content"][position]
                    delta = event["delta"]
                    if delta["type"] == "input_json_delta":
                        text = str(delta["partial_json"])
                        tool_input.setdefault(position, []).append(text)
                        continue
                    message = with_block(message, position, _extend(block, delta))
                    if delta["type"] == "text_delta":
                        yield {
                            "type": "message_update",
                            "message": message,
                            "assistantMessageEvent": {
                                "type": "text_delta",
                                "contentIndex": position,
                                "delta": delta["text"],
                            },
                        }
                elif kind == "content_block_stop":
                    position = positions.pop(event.get("index"), -1)
                    if position in tool_input:
                        text = "".join(tool_input.pop(position))
                        message = _with_input(message, position, text)
                elif kind == "message_stop":
                    is_complete = True
                elif kind == "message_delta":
                    # Counts are cumulative, and null where nothing new is known.
                    usage |= _counts(event.get("usage"))
                    message = {**message, "usage": _usage(usage, model)}
                    if event["delta"].get("stop_reason"):
                        reason = _stop_reason(event["delta"])
                        message = {**message, "stopReason": reason}
                elif kind == "error":
                    raise stream_error(_name(model), event.get("error") or event)
        if message["stopReason"] == "pending" or not is_complete:
            raise ProviderError(
                f"The {_name(model)} stream ended before the reply did.",
                kind="transient",
            )
    except FAILURES as error:
        failure = explain(
            *(error, _name(model), "Anthropic", address(model)[1], key),
            model.key_variable,
            client.timeout.read,
        )
        message = {**message, "stopReason": "error", "errorMessage": failure}
        transient = is_transient(error)
        overflow = is_overflow(error)
    except asyncio.CancelledError:
        message = {**message, "stopReason": "aborted", "errorMessage": ABORTED}
    for position, parts in tool_input.items():
        message = _with_input(message, position, "".join(parts))
    if not started:
        yield {"type": "message_start", "message": message}
    yield {
        "type": "message_end",
        "message": message,
        "transient": transient,
        "overflow": overflow,
    }


def _events(
    client: httpx.AsyncClient,
    key: str,
    model: Model,
    level: ThinkingLevel,
    messages: list[Message],
    prepare: Prepare,
    size: int | None,
) -> AsyncGenerator[dict[str, Any]]:
    system = [message for message in messages if message["role"] == "system"]
    is_disabled = level == "off" and model.is_known
    request: dict[str, object] = {
        "model": model.id,
        "max_tokens": output_limit(
            model.max_tokens or MAX_TOKENS, model.context_window, messages, size
        ),
        "stream": True,
        "system": "\n\n".join(
            section
            for message in system
            for section in message["sections"].values()
            if section
        ),
        "messages": _to_anthropic(messages, with_thinking=not is_disabled),
    }
    if tools := [tool for message in system for tool in message.get("toolsAdded", [])]:
        request["tools"] = [
            {
                "name": tool["name"],
                "description": tool["description"],
                "input_schema": tool["parameters"],
            }
            for tool in tools
        ]
    headers = {"anthropic-version": "2026-10-21"}
    if key:
        headers["x-api-key"] = key
    if level != "off":
        # shortcut: models before Claude 4.6 refuse this, add their token budgets when
        # somebody still needs a level for one of them.
        thinking: dict[str, object] = {"type": "adaptive", "display": "summarized"}
        request["output_config"] = {"effort": level}
        if model.is_known:
            # A signature is only valid for the prompt, tools and messages that came
            # before it. All of them can change, and the API would refuse the request.
            thinking["block_binding"] = {"prefix_mismatch_behavior": "drop_block"}
            headers["anthropic-beta"] = "thinking-binding-controls-2026-08-01"
        request["thinking"] = thinking
    elif is_disabled:
        request["thinking"] = {"type": "disabled"}
    return events(
        client,
        _name(model),
        key,
        f"{address(model)[0].rstrip('/')}/v1/messages",
        headers,
        request,
        prepare,
    )


def _name(model: Model) -> str:
    return "Anthropic" if model.provider == "anthropic" else model.provider


def address(model: Model) -> tuple[str, str]:
    """The base URL, and what to call it in an error."""
    # As with the official clients, an address in the code comes first. The variable is
    # not meant for the keys of other providers.
    is_theirs = model.provider != "anthropic" or model._has_registered_address
    if not is_theirs and (url := os.environ.get("ANTHROPIC_BASE_URL")):
        check_address(url, "ANTHROPIC_BASE_URL")
        return url, "ANTHROPIC_BASE_URL"
    return model.base_url, model._address_setting


def _stop_reason(delta: dict[str, Any]) -> Literal["stop", "length", "toolUse"]:
    match delta["stop_reason"]:
        case "end_turn" | "stop_sequence" | "pause_turn":
            return "stop"
        case "max_tokens":
            return "length"
        case "tool_use":
            return "toolUse"
        case "refusal":
            details = delta.get("stop_details") or {}
            if explanation := details.get("explanation"):
                raise ProviderError("", explanation)
            raise ProviderError("The model refused to complete the request.")
        case "model_context_window_exceeded":
            raise ProviderError(
                "The answer was cut off because the context is full.", kind="overflow"
            )
        case reason:
            raise ProviderError("Unhandled stop reason: ", reason)


def _with_input(
    message: AssistantMessage, position: int, text: str
) -> AssistantMessage:
    block = message["content"][position]
    if block["type"] != "toolCall":
        return message
    return with_block(message, position, with_arguments(block, text))


def _extend(
    block: TextContent | ThinkingContent | ToolCall, delta: dict[str, Any]
) -> TextContent | ThinkingContent | ToolCall:
    if block["type"] == "toolCall":
        return block
    if block["type"] == "text":
        if delta["type"] == "text_delta":
            return {"type": "text", "text": block["text"] + delta["text"]}
    elif delta["type"] == "thinking_delta":
        return {**block, "thinking": block["thinking"] + delta["thinking"]}
    elif delta["type"] == "signature_delta":
        return {**block, "thinkingSignature": delta["signature"]}
    return block


def _from_anthropic(
    block: dict[str, Any],
) -> TextContent | ThinkingContent | ToolCall | None:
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
        case "tool_use":
            return {
                "type": "toolCall",
                "id": str(block["id"]),
                "name": str(block["name"]),
                "arguments": {},
            }
    return None


def _to_anthropic(
    messages: list[Message], *, with_thinking: bool
) -> list[dict[str, object]]:
    """Leave the thinking out if it is disabled: `block_binding` is not allowed then."""
    result: list[dict[str, object]] = []
    tool_results: list[dict[str, object]] = []
    error_images: list[dict[str, object]] = []
    for message in messages:
        if message["role"] == "system":
            continue
        if message["role"] == "toolResult":
            # The results of one reply belong in one message.
            if not tool_results:
                result.append({"role": "user", "content": tool_results})
            given = message["content"]
            if message["isError"] and (images := images_in(given)):
                # The API refuses them in the result of an error, so as in pi they come
                # after all results.
                given = with_note(given, "(image attached after the tool results)")
                caption = (
                    "Images from the error result of tool call "
                    f"{message['toolCallId']} ({message['toolName']}):"
                )
                error_images.append({"type": "text", "text": caption})
                error_images += map(_image, images)
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": message["toolCallId"],
                    "content": _result(given),
                    "is_error": message["isError"],
                }
            )
            continue
        tool_results += error_images
        tool_results, error_images = [], []
        # The API rejects empty text, messages without content and unsigned thinking.
        content = []
        for block in message["content"]:
            if block["type"] == "text":
                if block["text"].strip():
                    content.append({"type": "text", "text": block["text"]})
            elif block["type"] == "image":
                content.append(_image(block))
            elif block["type"] == "toolCall":
                content.append(
                    {
                        "type": "tool_use",
                        "id": block["id"],
                        "name": block["name"],
                        "input": block["arguments"],
                    }
                )
            elif with_thinking and (signature := block.get("thinkingSignature")):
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
    tool_results += error_images
    return result


def _result(content: list[Content]) -> str | list[dict[str, object]]:
    """What a tool gave, as text if it is nothing else."""
    if not images_in(content):
        return joined_text(content)
    # Unlike in pi, without blank text, which the API refuses.
    blocks: list[dict[str, object]] = [
        _image(block)
        if block["type"] == "image"
        else {"type": "text", "text": block["text"]}
        for block in content
        if block["type"] == "image" or block["text"].strip()
    ]
    if all(block["type"] == "image" for block in blocks):
        blocks.insert(0, {"type": "text", "text": "(see attached image)"})
    return blocks


def _image(block: ImageContent) -> dict[str, object]:
    source = {"type": "base64", "media_type": block["mimeType"], "data": block["data"]}
    return {"type": "image", "source": source}


NAMES = (
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)
"""Where Anthropic puts the counts, and the only ones ppi reads."""


def _counts(raw: object) -> dict[str, int]:
    """The counts of a usage object. One that is not an object reports none.

    Anthropic sends null where nothing new is known, so those are left out: the reply
    adds to what came before.
    """
    source = fields(raw)
    return {
        name: reported
        for name in NAMES
        if (reported := count(source.get(name))) is not None
    }


def _usage(raw: Mapping[str, int], model: Model) -> Usage:
    input_ = raw.get("input_tokens", 0)
    output = raw.get("output_tokens", 0)
    cache_read = raw.get("cache_read_input_tokens", 0)
    cache_write = raw.get("cache_creation_input_tokens", 0)
    return {
        "input": input_,
        "output": output,
        "cacheRead": cache_read,
        "cacheWrite": cache_write,
        "totalTokens": input_ + output + cache_read + cache_write,
        "cost": cost(model, input_, output, cache_read, cache_write),
    }
