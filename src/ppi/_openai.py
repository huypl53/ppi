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
    ProviderError,
    ReplyEnd,
    events,
    explain,
    failure_kind,
    is_transient,
    with_arguments,
)
from ppi._models import Model, cost, output_limit
from ppi._types import (
    AssistantMessage,
    Message,
    MessageStart,
    MessageUpdate,
    ToolCall,
    Usage,
)

# shortcut: OpenRouter's reasoning_details and other opaque reasoning are not kept, add
# them when a provider needs them back, which matters most between tool calls.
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
    client: httpx.AsyncClient, key: str, model: Model, messages: list[Message]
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
    started = transient = False
    finish_reason = None
    calls: list[_Call] = []
    try:
        async with aclosing(_chunks(client, key, model, messages)) as chunks:
            # Read past the finish reason to the end: the usage comes after it.
            async for chunk in chunks:
                if error := chunk.get("error"):
                    detail = error.get("message") if isinstance(error, dict) else error
                    raise ProviderError(
                        f"{model.provider} error: ",
                        detail or error,
                        failure_kind(error),
                    )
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
            *(error, model.provider, "OpenAI", model.address_setting, key),
            model.key_variable,
        )
        message = {**message, "stopReason": "error", "errorMessage": failure}
        transient = is_transient(error)
    except asyncio.CancelledError:
        message = {**message, "stopReason": "aborted", "errorMessage": ABORTED}
    message = _with_calls(message, calls)
    if not started:
        yield {"type": "message_start", "message": message}
    yield {"type": "message_end", "message": message, "transient": transient}


def _chunks(
    client: httpx.AsyncClient, key: str, model: Model, messages: list[Message]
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
        request[name] = output_limit(model.max_tokens, model.context_window, messages)
    return events(
        client,
        model.provider,
        key,
        f"{model.base_url}/chat/completions",
        {"Authorization": f"Bearer {key}"} if key else {},
        request,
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
        # Some servers send an object instead of its JSON text.
        is_text = isinstance(arguments, str)
        call.arguments += arguments if is_text else json.dumps(arguments)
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
    for call in calls:
        block: ToolCall = {
            "type": "toolCall",
            "id": call.id,
            "name": call.name,
            "arguments": {},
        }
        content[call.position] = with_arguments(block, call.arguments)
    return {**message, "content": content}


def _stop_reason(reason: str, model: Model) -> Literal["stop", "length", "toolUse"]:
    match reason:
        case "stop" | "end":
            return "stop"
        case "length":
            return "length"
        case "tool_calls" | "function_call":
            return "toolUse"
    # Such as "error" and "network_error", which some servers send.
    kind = "transient" if "error" in str(reason) else None
    raise ProviderError(f"{model.provider} ended the reply with: ", reason, kind)


def _to_openai(messages: list[Message], model: Model) -> list[dict[str, object]]:
    # DeepSeek insists on the field, also where another model gave the answer.
    is_deepseek = model.provider == "deepseek" or "deepseek.com" in model.base_url
    result: list[dict[str, object]] = []
    for message in messages:
        if message["role"] == "system":
            text = "\n\n".join(filter(None, message["sections"].values()))
            result.append({"role": "system", "content": text})
        elif message["role"] == "user":
            result.append({"role": "user", "content": message["content"]})
        elif message["role"] == "toolResult":
            text = "\n".join(block["text"] for block in message["content"])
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
            thinking = [b for b in message["content"] if b["type"] == "thinking"]
            if thinking:
                signature = thinking[0].get("thinkingSignature")
                if signature in REASONING_FIELDS:
                    reply[signature] = "\n".join(b["thinking"] for b in thinking)
            result.append(reply)
    return result


def _usage(raw: dict[str, Any], model: Model) -> Usage:
    details = raw.get("prompt_tokens_details") or {}
    # DeepSeek and Moonshot, among others, have their own places for it.
    places = (
        details.get("cached_tokens"),
        raw.get("prompt_cache_hit_tokens"),
        raw.get("cached_tokens"),
    )
    cache_read = next((count for count in places if count is not None), 0)
    cache_write = details.get("cache_write_tokens") or 0
    # Unlike Anthropic's, this count includes the cached tokens.
    input_ = max(0, (raw.get("prompt_tokens") or 0) - cache_read - cache_write)
    output = raw.get("completion_tokens") or 0
    return {
        "input": input_,
        "output": output,
        "cacheRead": cache_read,
        "cacheWrite": cache_write,
        "totalTokens": input_ + output + cache_read + cache_write,
        "cost": cost(model, input_, output, cache_read, cache_write),
    }
