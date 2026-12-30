"""OpenAI's Responses API, streamed over plain HTTP. OpenAI stores nothing."""

import asyncio
import json
import re
import time
from collections.abc import AsyncGenerator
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
    events,
    explain,
    failure_kind,
    is_overflow,
    is_transient,
    with_arguments,
    with_block,
)
from ppi._models import (
    Model,
    cost,
    count,
    data_url,
    fields,
    images_in,
    joined_text,
    output_limit,
)
from ppi._types import (
    AssistantMessage,
    Content,
    Message,
    MessageStart,
    MessageUpdate,
    TextContent,
    ThinkingContent,
    ThinkingLevel,
    ToolCall,
    Usage,
)

TIER_PRICES = {"flex": 0.5, "priority": 2, "fast": 2}
"""What the service tiers cost, compared with the normal price. Copied from pi."""
FAST_PRICES = {"gpt-5.5": 2.5}
"""The models whose faster tiers have another price than that."""

type _Block = TextContent | ThinkingContent | ToolCall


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
        "api": model.api,
        "provider": model.provider,
        "model": model.id,
        "usage": _usage({}, model),
        "stopReason": "pending",
        "timestamp": time.time_ns() // 1_000_000,
    }
    started = transient = overflow = False
    positions: dict[int, int] = {}
    """Where the content has each output item that is not done yet."""
    arguments: dict[int, str] = {}
    """The JSON text of each tool call, by its position in the content."""
    try:
        async with aclosing(
            _events(client, key, model, level, messages, prepare, size)
        ) as replies:
            # Read past the last event to the end, so that the connection is reused.
            async for event in replies:
                kind = event.get("type")
                response = event.get("response") or {}
                if kind == "error" or event.get("error"):
                    raise _failure(model, event.get("error") or event)
                if response.get("id"):
                    message = {**message, "responseId": response["id"]}
                if not started:
                    started = True
                    yield {"type": "message_start", "message": message}
                index = event.get("output_index", -1)
                if kind in ("response.output_item.added", "response.output_item.done"):
                    item = event["item"]
                    block = _from_item(item)
                    if block is None:
                        continue
                    position = positions.get(index, len(message["content"]))
                    positions[index] = position
                    if block["type"] == "toolCall" and (
                        item.get("arguments") or position not in arguments
                    ):
                        arguments[position] = arguments_text(item.get("arguments"))
                    if kind == "response.output_item.done":
                        del positions[index]
                        if block["type"] == "thinking":
                            # The summary is not always repeated at the end.
                            block["thinking"] = block["thinking"] or _thinking(
                                message, position
                            )
                            block["thinkingSignature"] = _compact(item)
                        elif block["type"] == "text":
                            if item.get("id"):
                                block["textSignature"] = _text_signature(item)
                    message = with_block(message, position, block)
                elif index in positions:
                    position = positions[index]
                    block = message["content"][position]
                    if block["type"] == "toolCall":
                        if kind == "response.function_call_arguments.delta":
                            arguments[position] += event["delta"]
                        elif kind == "response.function_call_arguments.done":
                            arguments[position] = arguments_text(event["arguments"])
                    elif block["type"] == "thinking":
                        text = ""
                        if kind in (
                            "response.reasoning_summary_text.delta",
                            "response.reasoning_text.delta",
                        ):
                            text = event["delta"]
                        elif kind == "response.reasoning_summary_part.done":
                            text = "\n\n"
                        block = block.copy()
                        block["thinking"] += text
                        message = with_block(message, position, block)
                    elif kind in (
                        "response.output_text.delta",
                        "response.refusal.delta",
                    ):
                        block = block.copy()
                        block["text"] += event["delta"]
                        message = with_block(message, position, block)
                        yield {
                            "type": "message_update",
                            "message": message,
                            "assistantMessageEvent": {
                                "type": "text_delta",
                                "contentIndex": position,
                                "delta": event["delta"],
                            },
                        }
                elif kind in (
                    "response.completed",
                    "response.incomplete",
                    "response.failed",
                ):
                    usage = _usage(
                        response.get("usage") or {}, model, response.get("service_tier")
                    )
                    message = {**message, "usage": usage}
                    message = _with_encrypted(message, response.get("output") or [])
                    message = {
                        **message,
                        "stopReason": _stop_reason(kind, response, message, model),
                    }
        if message["stopReason"] == "pending":
            raise ProviderError(
                f"The {model.provider} stream ended before the reply did.",
                kind="transient",
            )
        for position in positions.values():
            block = message["content"][position]
            if message["stopReason"] == "toolUse" and block["type"] == "toolCall":
                raise ProviderError(
                    f"{model.provider} ended the reply, but did not finish the call of ",
                    block["name"],
                )
    except FAILURES as error:
        failure = explain(
            *(error, model.provider, "OpenAI", model._address_setting, key),
            model.key_variable,
            client.timeout.read,
        )
        message = {**message, "stopReason": "error", "errorMessage": failure}
        transient = is_transient(error)
        overflow = is_overflow(error)
    except asyncio.CancelledError:
        message = {**message, "stopReason": "aborted", "errorMessage": ABORTED}
    for position, text in arguments.items():
        block = message["content"][position]
        if block["type"] == "toolCall":
            message = with_block(message, position, with_arguments(block, text))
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
    # shortcut: no prompt_cache_key, which could find more of the input in the cache, add
    # it when the cache is missed too often: a provider does not know the session ID.
    request: dict[str, object] = {
        "model": model.id,
        "stream": True,
        "store": False,
        "input": _to_input(messages, model),
    }
    if tools := [
        tool
        for message in messages
        if message["role"] == "system"
        for tool in message.get("toolsAdded", [])
    ]:
        # If it is left out, the API makes the schema strict: no argument is optional.
        request["tools"] = [
            {"type": "function", **tool, "strict": False} for tool in tools
        ]
    if model.max_tokens:
        limit = output_limit(model.max_tokens, model.context_window, messages, size)
        # The API refuses less.
        request["max_output_tokens"] = max(16, limit)
    if level != "off":
        request["reasoning"] = {"effort": level, "summary": "auto"}
        request["include"] = ["reasoning.encrypted_content"]
    elif model.is_known:
        request["reasoning"] = {"effort": "none"}
    return events(
        client,
        model.provider,
        key,
        f"{model.base_url}/responses",
        {"Authorization": f"Bearer {key}"} if key else {},
        request,
        prepare,
    )


def _from_item(item: dict[str, Any]) -> _Block | None:
    match item["type"]:
        case "message":
            parts = item.get("content") or []
            text = "".join(
                part.get("text") or part.get("refusal") or "" for part in parts
            )
            return {"type": "text", "text": text}
        case "reasoning":
            parts = item.get("summary") or item.get("content") or []
            thinking = "\n\n".join(part["text"] for part in parts)
            return {"type": "thinking", "thinking": thinking}
        case "function_call":
            # As in pi, both IDs are kept: one for the result, one for the item itself.
            ids = [str(item[name]) for name in ("call_id", "id") if item.get(name)]
            return {
                "type": "toolCall",
                "id": "|".join(ids),
                "name": str(item["name"]),
                "arguments": {},
            }
    return None


def _with_encrypted(
    message: AssistantMessage, output: list[dict[str, Any]]
) -> AssistantMessage:
    """Azure gives the encrypted reasoning only in the last event."""
    encrypted = {
        item.get("id"): item["encrypted_content"]
        for item in output
        if item.get("encrypted_content")
    }
    for position, block in enumerate(message["content"]):
        if block["type"] == "thinking" and "thinkingSignature" in block:
            item = json.loads(block["thinkingSignature"])
            if not item.get("encrypted_content") and item.get("id") in encrypted:
                item["encrypted_content"] = encrypted[item["id"]]
                block = block.copy()
                block["thinkingSignature"] = _compact(item)
                message = with_block(message, position, block)
    return message


def _thinking(message: AssistantMessage, position: int) -> str:
    blocks = message["content"][position : position + 1]
    return "".join(b["thinking"] for b in blocks if b["type"] == "thinking")


def _text_signature(item: dict[str, Any]) -> str:
    signature = {"v": 1, "id": item["id"]}
    if item.get("phase"):
        signature["phase"] = item["phase"]
    return _compact(signature)


def _compact(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _failure(model: Model, error: object) -> ProviderError:
    kind = failure_kind(error)
    if isinstance(error, dict):
        parts = [str(error[name]) for name in ("code", "message") if error.get(name)]
        error = ": ".join(parts) or error
    return ProviderError(f"{model.provider} error: ", error, kind)


def _stop_reason(
    kind: str, response: dict[str, Any], message: AssistantMessage, model: Model
) -> Literal["stop", "length", "toolUse"]:
    if error := response.get("error"):
        raise _failure(model, error)
    reason = (response.get("incomplete_details") or {}).get("reason")
    status = kind.removeprefix("response.")
    if status == "completed":
        # The event does not always mean it.
        status = response.get("status") or status
    if status == "incomplete" and reason == "max_output_tokens":
        return "length"
    if status != "completed":
        raise ProviderError(
            f"{model.provider} ended the reply with: ", reason or status
        )
    has_calls = any(block["type"] == "toolCall" for block in message["content"])
    return "toolUse" if has_calls else "stop"


def _to_input(messages: list[Message], model: Model) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    sent: set[str] = set()
    """The IDs of the items so far. The API refuses to get one twice."""
    for message in messages:
        if message["role"] == "system":
            text = "\n\n".join(filter(None, message["sections"].values()))
            result.append({"role": "system", "content": text})
        elif message["role"] == "user":
            content = [_input(block) for block in message["content"]]
            result.append({"role": "user", "content": content})
        elif message["role"] == "toolResult":
            text = joined_text(message["content"])
            output: str | list[dict[str, str]] = text or "(no tool output)"
            if images := images_in(message["content"]):
                output = (
                    [_input({"type": "text", "text": text})] if text.strip() else []
                )
                output += map(_input, images)
            result.append(
                {
                    "type": "function_call_output",
                    "call_id": message["toolCallId"].split("|")[0],
                    "output": output,
                }
            )
        else:
            result += _to_items(message["content"], model, sent)
    return result


def _input(block: Content) -> dict[str, str]:
    if block["type"] == "image":
        return {"type": "input_image", "detail": "auto", "image_url": data_url(block)}
    return {"type": "input_text", "text": block["text"]}


def _to_items(
    content: list[_Block], model: Model, sent: set[str]
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    is_whole = True
    for block in content:
        if block["type"] == "thinking":
            item = _reasoning(block.get("thinkingSignature"), model)
            is_whole = is_whole and item is not None
        else:
            item = _to_item(block)
        if item:
            items.append(item)
    ids = [item["id"] for item in items if "id" in item]
    if not is_whole or len({*ids, *sent}) < len(ids) + len(sent):
        # The API refuses an item without the reasoning that led to it, which it knows
        # by the ID. So the answer goes back as one of another model would.
        others = [block for block in content if block["type"] != "thinking"]
        return [item for b in others if (item := _to_item(b, with_id=False))]
    sent.update(ids)
    # The API refuses reasoning without the item it led to, which is missing if the
    # reply reached its limit.
    while items and items[-1].get("type") == "reasoning":
        items.pop()
    return items


def _reasoning(signature: str | None, model: Model) -> dict[str, Any] | None:
    """The item in a signature, or None if the API would refuse it."""
    item = _json_object(signature)
    summary = item.get("summary")
    is_valid = (
        item.get("type") == "reasoning"
        and isinstance(item.get("id"), str)
        and isinstance(summary, list)
        and all(isinstance(part, dict) for part in summary)
        # OpenAI does not store the item. Compatible servers may not encrypt it.
        and (item.get("encrypted_content") or not model.is_known)
    )
    return item if is_valid else None


def _to_item(
    block: TextContent | ToolCall, *, with_id: bool = True
) -> dict[str, Any] | None:
    if block["type"] == "toolCall":
        call_id, _, id_ = block["id"].partition("|")
        item = {
            "type": "function_call",
            "call_id": call_id,
            "name": block["name"],
            "arguments": json.dumps(block["arguments"], ensure_ascii=False),
            "status": "completed",
        }
        return item | ({"id": id_} if with_id and _is_item_id(id_, "fc_") else {})
    if not block["text"].strip():
        return None
    signature = _json_object(block.get("textSignature"))
    phase = signature.get("phase")
    phase = {"phase": phase} if phase in ("commentary", "final_answer") else {}
    if not (with_id and _is_item_id(signature.get("id"), "msg_")):
        return {"role": "assistant", "content": block["text"], **phase}
    return {
        "type": "message",
        "id": signature["id"],
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": block["text"], "annotations": []}],
        **phase,
    }


def _json_object(text: str | None) -> dict[str, Any]:
    """An empty one if it is something else, which a session file may hold."""
    try:
        value = json.loads(text or "{}")
    except (ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def _is_item_id(id_: object, prefix: str) -> bool:
    """Whether the API takes it. Compatible servers have IDs of their own.

    OpenAI documents the length only for the ID of a call. As in pi, it holds for all.
    """
    return (
        isinstance(id_, str)
        and id_.startswith(prefix)
        and re.fullmatch("[a-zA-Z0-9_-]{1,64}", id_) is not None
    )


def _usage(raw: object, model: Model, tier: str | None = None) -> Usage:
    """A usage that is not an object reports nothing."""
    source = fields(raw)
    details = fields(source.get("input_tokens_details"))
    cache_read = count(details.get("cached_tokens")) or 0
    cache_write = count(details.get("cache_write_tokens")) or 0
    # As in chat completions, this count includes the cached tokens.
    input_ = max(0, (count(source.get("input_tokens")) or 0) - cache_read - cache_write)
    output = count(source.get("output_tokens")) or 0
    prices = cost(model, input_, output, cache_read, cache_write)
    factor = TIER_PRICES.get(tier or "", 1)
    if factor > 1:
        factor = FAST_PRICES.get(model.id, factor)
    return {
        "input": input_,
        "output": output,
        "cacheRead": cache_read,
        "cacheWrite": cache_write,
        "reasoning": count(
            fields(source.get("output_tokens_details")).get("reasoning_tokens")
        )
        or 0,
        "totalTokens": count(source.get("total_tokens")) or 0,
        "cost": {
            "input": prices["input"] * factor,
            "output": prices["output"] * factor,
            "cacheRead": prices["cacheRead"] * factor,
            "cacheWrite": prices["cacheWrite"] * factor,
            "total": prices["total"] * factor,
        },
    }
