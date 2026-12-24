"""Replies that an extension streams itself, for a protocol that ppi does not know."""

import asyncio
import json
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Annotated, Any

import httpx
from pydantic import Field, TypeAdapter, ValidationError

from ppi._contract import contained, json_copy, problems
from ppi._http import (
    ABORTED,
    Prepare,
    ProviderError,
    ReplyEnd,
    explain,
    failure_kind,
    is_transient,
    with_arguments,
)
from ppi._models import Model, cost
from ppi._signal import CancelSignal
from ppi._types import (
    AssistantMessage,
    Message,
    MessageStart,
    MessageUpdate,
    StreamEvent,
    TextContent,
    ThinkingContent,
    ThinkingLevel,
    TokenCounts,
    Tool,
    Usage,
    describe,
)

SILENCE_SECONDS = 600.0
"""How long nothing may come, the same as for the built-in providers."""

CLEANUP_SECONDS = 0.1
"""How long the function may take to end once its reply is over or not wanted."""


@dataclass(frozen=True)
class StreamRequest:
    """What the `stream_simple` function of a provider gets.

    Only ppi creates requests. Later versions may add fields.
    """

    model: Model
    api_key: str = field(repr=False)
    """Empty if the provider was registered without an `apiKey`."""
    system_prompt: str
    messages: list[Message]
    """The conversation, without system messages."""
    tools: list[Tool]
    thinking_level: ThinkingLevel
    """"off" can also mean that nobody chose one."""
    signal: CancelSignal
    """Set once the reply is not wanted any more, for code in threads. The function itself
    is cancelled."""
    on_payload: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] = field(
        repr=False
    )
    """Await this with the body of the request, and send what it returns: so
    `before_provider_request` handlers see and change it."""


type StreamFunction = Callable[[StreamRequest], AsyncGenerator[StreamEvent]]

_EVENT: TypeAdapter[StreamEvent] = TypeAdapter(
    Annotated[StreamEvent, Field(discriminator="type")]
)


async def stream(
    client: httpx.AsyncClient,  # noqa: ARG001, the function has its own
    key: str,
    model: Model,
    level: ThinkingLevel,
    messages: list[Message],
    prepare: Prepare,
) -> AsyncGenerator[MessageStart | MessageUpdate | ReplyEnd]:
    """Stream one reply, and end it like the built-in providers whatever goes wrong."""
    function = model.stream_simple
    assert function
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
    system = [message for message in messages if message["role"] == "system"]
    request = StreamRequest(
        model=model,
        api_key=key,
        system_prompt="\n\n".join(
            section
            for message in system
            for section in message["sections"].values()
            if section
        ),
        messages=[message for message in messages if message["role"] != "system"],
        tools=[tool for message in system for tool in message.get("toolsAdded", [])],
        thinking_level=level,
        signal=CancelSignal(),
        on_payload=prepare,
    )
    # None comes after the last event.
    events: asyncio.Queue[object] = asyncio.Queue()
    producer: asyncio.Task[None] | None = None
    started = transient = is_cancelled = False
    try:
        # A run that has been cancelled ends here, before anything is sent.
        await asyncio.sleep(0)
        producer = asyncio.create_task(_produce(function, request, events))
        producer.add_done_callback(lambda _: events.put_nowait(None))
        while message["stopReason"] == "pending":
            event = await _next(events, producer, model)
            if not started:
                started = True
                yield {"type": "message_start", "message": message}
            message = _extended(message, event, model)
            if event["type"] == "text_delta":
                yield {
                    "type": "message_update",
                    "message": message,
                    "assistantMessageEvent": {
                        "type": "text_delta",
                        "contentIndex": len(message["content"]) - 1,
                        "delta": event["delta"],
                    },
                }
    except asyncio.CancelledError:
        is_cancelled = True
    except Exception as error:  # noqa: BLE001, extensions raise what they want
        failure = _failure(error, model)
        transient = is_transient(failure)
        text = explain(
            *(failure, model.provider, model.api, model.address_setting, key),
            model.key_variable,
        )
        message = {**message, "stopReason": "error", "errorMessage": text}
    finally:
        request.signal._set()
        if producer:
            if message["stopReason"] in ("pending", "error"):
                producer.cancel()
            try:
                await asyncio.wait([producer], timeout=CLEANUP_SECONDS)
            except asyncio.CancelledError:
                is_cancelled = True
            producer.cancel()
    if is_cancelled:
        transient = False
        message = {**message, "stopReason": "aborted", "errorMessage": ABORTED}
    if not started:
        yield {"type": "message_start", "message": message}
    yield {"type": "message_end", "message": message, "transient": transient}


async def _produce(
    function: StreamFunction, request: StreamRequest, events: asyncio.Queue[object]
) -> None:
    """Run the function in this one task, which can be given up if it hangs."""
    with contained():
        reply = function(request)
        if not isinstance(reply, AsyncGenerator):
            if asyncio.iscoroutine(reply):
                reply.close()
            raise TypeError(
                "stream_simple must be an async generator: `async def` with `yield`"
            )
        async with aclosing(reply):
            async for event in reply:
                if event is None:
                    raise TypeError("stream_simple yielded None")
                if request.signal.cancelled:
                    return
                events.put_nowait(event)
                # One that never waits must not keep the reader from its turn.
                await asyncio.sleep(0)


async def _next(
    events: asyncio.Queue[object], producer: asyncio.Task[None], model: Model
) -> StreamEvent:
    try:
        async with asyncio.timeout(SILENCE_SECONDS):
            event = await events.get()
    except TimeoutError:
        raise ProviderError(
            f"{model.provider} sent nothing for {SILENCE_SECONDS:g} seconds.",
            kind="transient",
        ) from None
    if event is None:
        if not producer.cancelled() and (error := producer.exception()):
            raise error
        raise ProviderError(
            f"The {model.provider} stream ended before the reply did.", kind="transient"
        )
    try:
        # A copy, because the function may go on to change what it has yielded.
        return json_copy(_EVENT.validate_python(event, strict=True))
    except ValidationError as error:
        reason = "; ".join(problems(error)[:3])
    except (TypeError, ValueError, RecursionError) as error:
        reason = f"it does not fit in JSON: {error}"
    raise ProviderError(
        f"The extension of {model.provider} yielded something that is no event of a "
        "stream: ",
        reason,
    )


def _failure(error: Exception, model: Model) -> ProviderError:
    if isinstance(error, ProviderError):
        return error
    text = describe(error, with_type=True)
    is_status = isinstance(error, httpx.HTTPStatusError)
    status = error.response.status_code if is_status else None
    kind = "transient" if is_transient(error) else failure_kind(text, status)
    return ProviderError(f"The request to {model.provider} failed: ", text, kind)


def _extended(
    message: AssistantMessage, event: StreamEvent, model: Model
) -> AssistantMessage:
    """Replace, never mutate: subscribers may keep earlier messages."""
    content = message["content"]
    last = content[-1] if content else None
    match event["type"]:
        case "text_delta":
            text: TextContent = {"type": "text", "text": event["delta"]}
            # A signature ends a block.
            if last and last["type"] == "text" and "textSignature" not in last:
                content = content[:-1]
                text["text"] = last["text"] + text["text"]
            if "signature" in event:
                text["textSignature"] = event["signature"]
            return {**message, "content": [*content, text]}
        case "thinking_delta":
            thinking: ThinkingContent = {"type": "thinking", "thinking": event["delta"]}
            if last and last["type"] == "thinking" and "thinkingSignature" not in last:
                content = content[:-1]
                thinking["thinking"] = last["thinking"] + thinking["thinking"]
            if "signature" in event:
                thinking["thinkingSignature"] = event["signature"]
            return {**message, "content": [*content, thinking]}
        case "toolcall_end":
            call = event["toolCall"]
            call = with_arguments(call, json.dumps(call["arguments"]))
            return {**message, "content": [*content, call]}
        case "usage":
            return {**message, "usage": _usage(event["usage"], model)}
        case "done":
            return {**message, "stopReason": event["reason"]}


def _usage(counts: TokenCounts, model: Model) -> Usage:
    input_, output = counts.get("input", 0), counts.get("output", 0)
    cache_read, cache_write = counts.get("cacheRead", 0), counts.get("cacheWrite", 0)
    return {
        "input": input_,
        "output": output,
        "cacheRead": cache_read,
        "cacheWrite": cache_write,
        "totalTokens": input_ + output + cache_read + cache_write,
        "cost": cost(model, input_, output, cache_read, cache_write),
    }
