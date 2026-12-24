"""Chat completions of OpenAI and compatible servers, streamed over plain HTTP."""

import time
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any, Literal

import httpx

from ppi._http import FAILURES, ProviderError, events, explain
from ppi._models import Model, cost, output_limit
from ppi._types import (
    AssistantMessage,
    Message,
    MessageEnd,
    MessageStart,
    MessageUpdate,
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


async def stream(
    client: httpx.AsyncClient, key: str, model: Model, messages: list[Message]
) -> AsyncGenerator[MessageStart | MessageUpdate | MessageEnd]:
    """Stream one reply. As in pi, a failure ends it with an "error" message."""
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
    started = False
    finish_reason = None
    try:
        async with aclosing(_chunks(client, key, model, messages)) as chunks:
            # Read past the finish reason to the end: the usage comes after it.
            async for chunk in chunks:
                if error := chunk.get("error"):
                    detail = error.get("message") if isinstance(error, dict) else error
                    raise ProviderError(f"{model.provider} error: {detail or error}")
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
                    for field in REASONING_FIELDS:
                        text = delta.get(field)
                        if text and isinstance(text, str):
                            message = _append_thinking(message, text, field)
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
                    finish_reason = choice.get("finish_reason") or finish_reason
        if not finish_reason:
            raise ProviderError(
                f"The {model.provider} stream ended before the reply did. Try again."
            )
        message = {**message, "stopReason": _stop_reason(finish_reason, model)}
    except FAILURES as error:
        failure = explain(error, model.provider, "OpenAI", model.address_setting, key)
        message = {**message, "stopReason": "error", "errorMessage": failure}
    if not started:
        yield {"type": "message_start", "message": message}
    yield {"type": "message_end", "message": message}


def _chunks(
    client: httpx.AsyncClient, key: str, model: Model, messages: list[Message]
) -> AsyncGenerator[dict[str, Any]]:
    request: dict[str, object] = {
        "model": model.id,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": _to_openai(messages),
    }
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
    message: AssistantMessage, text: str, field: str
) -> AssistantMessage:
    content = list(message["content"])
    if content and content[-1]["type"] == "thinking":
        content[-1] = {**content[-1], "thinking": content[-1]["thinking"] + text}
    else:
        # As in pi, the signature is the field in which the reasoning goes back.
        content.append(
            {"type": "thinking", "thinking": text, "thinkingSignature": field}
        )
    return {**message, "content": content}


def _stop_reason(reason: str, model: Model) -> Literal["stop", "length"]:
    match reason:
        case "stop" | "end":
            return "stop"
        case "length":
            return "length"
    raise ProviderError(f"{model.provider} ended the reply with: {reason}")


def _to_openai(messages: list[Message]) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for message in messages:
        if message["role"] == "system":
            text = "\n\n".join(message["sections"].values())
            result.append({"role": "system", "content": text})
        elif message["role"] == "user":
            result.append({"role": "user", "content": message["content"]})
        elif message["stopReason"] != "error":
            text = "".join(
                block["text"] for block in message["content"] if block["type"] == "text"
            )
            if text.strip():
                reply: dict[str, object] = {"role": "assistant", "content": text}
                thinking = [b for b in message["content"] if b["type"] == "thinking"]
                if thinking:
                    field = thinking[0].get("thinkingSignature")
                    if field in REASONING_FIELDS:
                        reply[field] = "\n".join(b["thinking"] for b in thinking)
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
