"""Chat completions of OpenAI and compatible servers, streamed over plain HTTP."""

import asyncio
import json
import time
from collections.abc import AsyncGenerator
from contextlib import aclosing
from dataclasses import dataclass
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
    stream_error,
    with_arguments,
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
    ImageContent,
    Message,
    MessageStart,
    MessageUpdate,
    ThinkingContent,
    ThinkingLevel,
    ToolCall,
    Usage,
)

REASONING_FIELDS = ("reasoning_content", "reasoning", "reasoning_text")
"""Where servers put the reasoning, which the API itself does not define."""


# Pi's list of services that only know the old name of the output limit.
OLD_LIMIT_PROVIDERS = (
    *("ant-ling", "cloudflare-ai-gateway", "deepseek", "moonshotai", "moonshotai-cn"),
    *("nvidia", "together", "zai", "zai-coding-cn"),
)
OLD_LIMIT_HOSTS = (
    *("api.ant-ling.com", "api.moonshot.", "api.together.ai", "api.together.xyz"),
    *("api.z.ai", "chutes.ai", "deepseek.com", "gateway.ai.cloudflare.com"),
    *("integrate.api.nvidia.com", "open.bigmodel.cn"),
)


@dataclass
class _Call:
    """A tool call while it streams in."""

    position: int
    """In the content of the message."""
    index: object
    id: str = ""
    name: str = ""
    arguments: str = ""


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
    finish_reason = None
    calls: list[_Call] = []
    details: list[dict[str, Any]] = []
    try:
        async with aclosing(
            _chunks(client, key, model, level, messages, prepare, size)
        ) as chunks:
            # Read past the finish reason to the end: the usage comes after it.
            async for chunk in chunks:
                if error := chunk.get("error"):
                    raise stream_error(model.provider, error)
                if chunk.get("id") and "responseId" not in message:
                    message = {**message, "responseId": chunk["id"]}
                answered = chunk.get("model") or model.id
                if answered != model.id and "responseModel" not in message:
                    message = {**message, "responseModel": answered}
                if not started:
                    started = True
                    yield {"type": "message_start", "message": message}
                if chunk.get("usage"):
                    message = {**message, "usage": _usage(chunk["usage"], model)}
                # The chunk with the usage has no choices.
                for choice in chunk.get("choices") or []:
                    if choice.get("usage") and not chunk.get("usage"):
                        message = {**message, "usage": _usage(choice["usage"], model)}
                    delta = choice.get("delta") or {}
                    for name in REASONING_FIELDS:
                        text = delta.get(name)
                        if text and isinstance(text, str):
                            message = _append_thinking(message, text, name)
                            break
                    for part in delta.get("reasoning_details") or []:
                        if isinstance(part, dict):
                            if not _thinking(message):
                                message = _append_thinking(message, "", "")
                            _add_detail(details, part)
                    if text := delta.get("content"):
                        if not isinstance(text, str):
                            raise ProviderError(
                                f"{model.provider} sent content that is not text."
                            )
                        message, index = _append_text(message, text)
                        yield {
                            "type": "message_update",
                            "message": message,
                            "assistantMessageEvent": {
                                "type": "text_delta",
                                "contentIndex": index,
                                "delta": text,
                            },
                        }
                    for part in delta.get("tool_calls") or []:
                        if isinstance(part, dict):
                            message = _add_call_part(message, calls, part)
                    finish_reason = choice.get("finish_reason") or finish_reason
        if not finish_reason:
            raise ProviderError(
                f"The {model.provider} stream ended before the reply did.",
                kind="transient",
            )
        stop_reason = _stop_reason(finish_reason, model)
        if stop_reason == "toolUse" and all(
            block["type"] == "thinking" for block in message["content"]
        ):
            raise ProviderError(
                f"{model.provider} ended the reply to call tools, but sent none in "
                "delta.tool_calls. ppi does not read the old function_call field or a "
                "reply that is not streamed: use a server that streams tool calls."
            )
        message = {**message, "stopReason": stop_reason}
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
    message = _with_details(_with_calls(message, calls), details)
    if not started:
        yield {"type": "message_start", "message": message}
    yield {
        "type": "message_end",
        "message": message,
        "transient": transient,
        "overflow": overflow,
    }


def _chunks(
    client: httpx.AsyncClient,
    key: str,
    model: Model,
    level: ThinkingLevel,
    messages: list[Message],
    prepare: Prepare,
    size: int | None,
) -> AsyncGenerator[dict[str, Any]]:
    request: dict[str, object] = {
        "model": model.id,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": _to_openai(messages, model),
    }
    if tools := [
        tool
        for message in messages
        if message["role"] == "system"
        for tool in message.get("toolsAdded", [])
    ]:
        request["tools"] = [{"type": "function", "function": tool} for tool in tools]
    if model.max_tokens:
        old_name = model.provider in OLD_LIMIT_PROVIDERS or any(
            host in model.base_url.lower() for host in OLD_LIMIT_HOSTS
        )
        name = "max_tokens" if old_name else "max_completion_tokens"
        request[name] = output_limit(
            model.max_tokens, model.context_window, messages, size
        )
    # shortcut: services with a parameter of their own, such as z.ai and Together, ignore
    # or refuse this one, add theirs when somebody needs a level there.
    if level != "off":
        request["reasoning_effort"] = level
    elif model.is_known:
        request["reasoning_effort"] = "none"
    return events(
        client,
        model.provider,
        key,
        f"{model.base_url}/chat/completions",
        {"Authorization": f"Bearer {key}"} if key else {},
        request,
        prepare,
    )


def _append_text(message: AssistantMessage, text: str) -> tuple[AssistantMessage, int]:
    # Replace, never mutate: subscribers may keep earlier messages.
    content = list(message["content"])
    if content and content[-1]["type"] == "text":
        content[-1] = {"type": "text", "text": content[-1]["text"] + text}
    else:
        content.append({"type": "text", "text": text})
    return {**message, "content": content}, len(content) - 1


def _append_thinking(
    message: AssistantMessage, text: str, name: str
) -> AssistantMessage:
    content = list(message["content"])
    if content and content[-1]["type"] == "thinking":
        content[-1] = {**content[-1], "thinking": content[-1]["thinking"] + text}
    else:
        # As in pi, the signature is the field in which the reasoning goes back.
        content.append(
            {"type": "thinking", "thinking": text, "thinkingSignature": name}
        )
    return {**message, "content": content}


def _thinking(message: AssistantMessage) -> list[ThinkingContent]:
    return [block for block in message["content"] if block["type"] == "thinking"]


def _add_detail(details: list[dict[str, Any]], part: dict[str, Any]) -> None:
    """Add what OpenRouter sends of the reasoning, by pi's rule.

    It wants whole details back, but streams text in parts, and the signature after it.
    """
    names = {"reasoning.text": "text", "reasoning.summary": "summary"}
    if name := names.get(str(part.get("type"))):
        text = part.get(name)
        part = {**part, name: text if isinstance(text, str) else ""}
        last = details[-1] if details else {}
        indexes = {last.get("index"), part.get("index")} - {None}
        if last.get("type") == part["type"] and len(indexes) < 2:
            known = {
                key: value for key, value in last.items() if value not in (None, "")
            }
            details[-1] = {**part, **known, name: last[name] + part[name]}
            return
    details.append(part)


def _with_details(
    message: AssistantMessage, details: list[dict[str, Any]]
) -> AssistantMessage:
    """As in pi, they take the place of the signature."""
    if not details:
        return message
    content = list(message["content"])
    place = content.index(first := _thinking(message)[0])
    signature = json.dumps(details, ensure_ascii=False, separators=(",", ":"))
    content[place] = {**first, "thinkingSignature": signature}
    return {**message, "content": content}


def _details(thinking: ThinkingContent) -> list[dict[str, Any]]:
    """Those in the signature. None if it is something else, as a session file may hold."""
    try:
        details = json.loads(thinking.get("thinkingSignature") or "[]")
    except (ValueError, RecursionError):
        return []
    is_valid = isinstance(details, list) and all(isinstance(d, dict) for d in details)
    return details if is_valid else []


def _add_call_part(
    message: AssistantMessage, calls: list[_Call], part: dict[str, Any]
) -> AssistantMessage:
    function = part.get("function") or {}
    index = part.get("index")
    id_ = str(part.get("id") or "")
    name = str(function.get("name") or "")
    arguments = function.get("arguments")
    call = _find_call(calls, index, id_, name, arguments)
    if call is None:
        call = _Call(len(message["content"]), index)
        calls.append(call)
        block: ToolCall = {
            "type": "toolCall",
            "id": id_,
            "name": name,
            "arguments": {},
        }
        message = {**message, "content": [*message["content"], block]}
    if index is not None:
        call.index = index
    call.id = call.id or id_
    call.name = call.name or name
    if arguments:
        call.arguments += arguments_text(arguments)
    return message


def _find_call(
    calls: list[_Call], index: object, id_: str, name: str, arguments: object
) -> _Call | None:
    """The call that a part continues, or None if it starts one.

    By the API, each part has the index of its call, and the first one has the ID and the
    name. Some servers leave out the index or the ID, give every call the same one, change
    them within a call, or repeat the name. So a part with the name of the call it would
    continue only starts another one if that call is complete.
    """
    same = [call for call in calls if index is not None and call.index == index]
    same = same or [call for call in calls if id_ and call.id == id_]
    if not same:
        # Two of the three are enough to say that this is another call.
        if not calls or [index is not None, bool(id_), bool(name)].count(True) > 1:
            return None
        same = calls
    call = same[-1]
    if name and call.name and name != call.name:
        return None
    if name and (_is_object(call.arguments) or not (call.arguments or arguments)):
        # Without arguments, it may also be the last part of the same call.
        if arguments or not id_ or id_ != call.id:
            return None
    return call


def _is_object(text: str) -> bool:
    # Most parts end elsewhere, and need not be parsed.
    if not text.rstrip().endswith("}"):
        return False
    try:
        json.loads(text, strict=False)
    except (ValueError, RecursionError):
        return False
    return True


def _with_calls(message: AssistantMessage, calls: list[_Call]) -> AssistantMessage:
    """Complete the tool calls."""
    content = list(message["content"])
    # From the last one, so that the positions of the others stay right.
    for call in reversed(calls):
        blocks: list[ToolCall] = []
        for text in _split(call.arguments):
            # One without an ID gets one that is unique in the session.
            block: ToolCall = {
                "type": "toolCall",
                "id": "" if blocks else call.id,
                "name": call.name,
                "arguments": {},
            }
            blocks.append(with_arguments(block, text))
        content[call.position : call.position + 1] = blocks
    return {**message, "content": content}


def _split(arguments: str) -> list[str]:
    """The arguments of each call, if a server joined parallel calls into one.

    Then they are JSON objects in a row, and nothing else. A server may also repeat the
    arguments of one call, so equal objects count once.
    """
    decoder = json.JSONDecoder(strict=False)
    found: dict[str, str] = {}
    rest = arguments.strip()
    try:
        while rest:
            value, end = decoder.raw_decode(rest)
            if not isinstance(value, dict):
                return [arguments]
            # As text, because True equals 1 in Python.
            found.setdefault(json.dumps(value, sort_keys=True), rest[:end])
            rest = rest[end:].lstrip()
    except (ValueError, RecursionError):
        return [arguments]
    return list(found.values()) or [arguments]


def _stop_reason(reason: str, model: Model) -> Literal["stop", "length", "toolUse"]:
    match reason:
        case "stop" | "end":
            return "stop"
        case "length":
            return "length"
        case "tool_calls" | "function_call":
            return "toolUse"
    # Such as "error" and "network_error", which some servers send.
    kind = "transient" if "error" in str(reason) else failure_kind(reason)
    raise ProviderError(f"{model.provider} ended the reply with: ", reason, kind)


def _to_openai(messages: list[Message], model: Model) -> list[dict[str, object]]:
    # DeepSeek insists on the field, also where another model gave the answer.
    is_deepseek = model.provider == "deepseek" or "deepseek.com" in model.base_url
    result: list[dict[str, object]] = []
    images: list[dict[str, object]] = []
    """Those of the results so far. Only a message of the user can have images."""

    def add_images() -> None:
        if images:
            note = {"type": "text", "text": "Attached image(s) from tool result:"}
            result.append({"role": "user", "content": [note, *images]})
            images.clear()

    for message in messages:
        if message["role"] != "toolResult":
            add_images()
        if message["role"] == "system":
            text = "\n\n".join(filter(None, message["sections"].values()))
            result.append({"role": "system", "content": text})
        elif message["role"] == "user":
            content = [
                _image(block) if block["type"] == "image" else block
                for block in message["content"]
            ]
            result.append({"role": "user", "content": content})
        elif message["role"] == "toolResult":
            text = joined_text(message["content"])
            if found := images_in(message["content"]):
                images += map(_image, found)
                text = text if text.strip() else "(see attached image)"
            result.append(
                {
                    "role": "tool",
                    "tool_call_id": message["toolCallId"],
                    "content": text or "(no tool output)",
                }
            )
        else:
            text = "".join(
                block["text"] for block in message["content"] if block["type"] == "text"
            )
            calls = [
                {
                    "id": block["id"],
                    "type": "function",
                    "function": {
                        "name": block["name"],
                        "arguments": json.dumps(block["arguments"], ensure_ascii=False),
                    },
                }
                for block in message["content"]
                if block["type"] == "toolCall"
            ]
            if not text.strip() and not calls:
                continue
            reply: dict[str, object] = {
                "role": "assistant",
                "content": text if text.strip() else None,
            }
            if calls:
                reply["tool_calls"] = calls
            if is_deepseek:
                reply["reasoning_content"] = ""
            if thinking := _thinking(message):
                signature = thinking[0].get("thinkingSignature")
                if details := _details(thinking[0]):
                    reply["reasoning_details"] = details
                elif signature in REASONING_FIELDS:
                    reply[signature] = "\n".join(b["thinking"] for b in thinking)
            result.append(reply)
    add_images()
    return result


def _image(block: ImageContent) -> dict[str, object]:
    return {"type": "image_url", "image_url": {"url": data_url(block)}}


def _usage(raw: object, model: Model) -> Usage:
    """A usage that is not an object reports nothing."""
    source = fields(raw)
    details = fields(source.get("prompt_tokens_details"))
    # DeepSeek and Moonshot, among others, have their own places for it.
    places = (
        details.get("cached_tokens"),
        source.get("prompt_cache_hit_tokens"),
        source.get("cached_tokens"),
    )
    cache_read = next(
        (found for place in places if (found := count(place)) is not None), 0
    )
    cache_write = count(details.get("cache_write_tokens")) or 0
    # Unlike Anthropic's, this count includes the cached tokens.
    input_ = max(
        0, (count(source.get("prompt_tokens")) or 0) - cache_read - cache_write
    )
    output = count(source.get("completion_tokens")) or 0
    return {
        "input": input_,
        "output": output,
        "cacheRead": cache_read,
        "cacheWrite": cache_write,
        "totalTokens": input_ + output + cache_read + cache_write,
        "cost": cost(model, input_, output, cache_read, cache_write),
    }
