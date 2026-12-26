"""Providers that extensions add, and the model calls that they make themselves."""

import asyncio
import json
import signal
import time
from collections.abc import AsyncGenerator, Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from fake_server import (
    MESSAGE_START,
    Barrier,
    FakeServer,
    anthropic_reply,
    anthropic_text,
    anthropic_tools,
    openai_reply,
)
from real_pi import run_pi
from test_abort import started
from test_cli import PPI, run
from test_extension_events import entries, talk, until
from test_extensions import write
from test_queue import asked
from test_retry import outline

from ppi import (
    AgentEvent,
    APIKeyError,
    AssistantMessage,
    ExtensionAPI,
    ExtensionContext,
    ExtensionError,
    ModelNotFoundError,
    SessionClosedError,
    SettingsError,
    StreamEvent,
    StreamRequest,
    ToolContext,
    ToolResultMessage,
    Usage,
    UserMessage,
    create_agent_session,
)

KEY = "sk-acme/+1"
COST = {"input": 1, "output": 2, "cacheRead": 0.5, "cacheWrite": 4}
type Stream = Callable[[StreamRequest], AsyncGenerator[StreamEvent]]


@pytest.fixture(autouse=True)
def acme_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ACME_KEY", KEY)


def acme(stream: Stream, name: str = "acme") -> Callable[[ExtensionAPI], None]:
    def extension(pi: ExtensionAPI) -> None:
        pi.register_provider(
            name,
            {
                "apiKey": "$ACME_KEY",
                "api": "acme-chat",
                "models": [{"id": "one", "cost": COST}],
            },
            stream_simple=stream,
        )

    return extension


async def ask(
    *extensions: Callable[[ExtensionAPI], None], prompt: str = "Hi", **options: Any
) -> tuple[AssistantMessage, list[AgentEvent], list[dict[str, Any]]]:
    """The last answer, the events and the entries of a session with one prompt."""
    seen: list[AgentEvent] = []
    options.setdefault("model", "acme/one")
    async with await create_agent_session(extensions=extensions, **options) as session:
        session.subscribe(seen.append)
        await session.prompt(prompt)
        answer = session.messages[-1]
        assert answer["role"] == "assistant"
        assert session.session_file
        return answer, seen, entries(session.session_file)


def compatible(url: str, api: str) -> Callable[[ExtensionAPI], None]:
    def extension(pi: ExtensionAPI) -> None:
        models = [{"id": "one", "cost": COST, "maxTokens": 500}]
        config = {"baseUrl": url, "apiKey": "$ACME_KEY", "api": api, "models": models}
        pi.register_provider("acme", config)

    return extension


@pytest.mark.parametrize(
    "options",
    [
        {"model": "acme/one"},
        {"model": "one"},
        {
            "model": None,
            "settings": {"defaultProvider": "acme", "defaultModel": "one"},
        },
    ],
)
async def test_a_registered_provider_is_chosen_like_a_built_in_one(
    server: FakeServer, options: dict[str, Any]
) -> None:
    server.reply(*openai_reply("Hello", model="one"))
    extension = compatible(f"{server.url}/v1", "openai-completions")
    answer, _, _ = await ask(extension, **options)
    (request,) = server.requests
    assert request.path == "/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert (answer["provider"], answer["model"]) == ("acme", "one")
    assert answer["stopReason"] == "stop"
    assert answer["usage"]["cost"]["output"] == 200 * 2 / 1e6


async def test_anthropic_protocol_of_another_provider(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Meant for the key of Anthropic only.
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:1")
    server.reply(*anthropic_reply("Hello"))
    server.reply("No", status=401)
    extension = compatible(server.url, "anthropic-messages")
    answer, _, _ = await ask(extension)
    assert (answer["provider"], answer["api"]) == ("acme", "anthropic-messages")
    assert server.requests[0].headers["x-api-key"] == KEY
    answer, _, _ = await ask(extension)
    assert answer.get("errorMessage") == (
        "acme error 401: No. Check the key in ACME_KEY, and what it may be used for."
    )


async def test_replacing_a_built_in_provider(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:1")

    def redirect(pi: ExtensionAPI) -> None:
        pi.register_provider("anthropic", {"baseUrl": server.url})

    def replace(pi: ExtensionAPI) -> None:
        pi.register_provider("anthropic", {"models": [{"id": "own"}]})

    server.reply(*anthropic_reply("Hello"))
    answer, _, _ = await ask(redirect, model=None)
    assert answer["usage"]["cost"]["total"] > 0
    assert server.requests[0].headers["x-api-key"] == "dummy-key"
    contexts: list[ExtensionContext] = []

    def look(pi: ExtensionAPI) -> None:
        pi.on("session_start")(lambda event, ctx: contexts.append(ctx))

    async with talk(redirect, replace, look):
        # The last registration counts, and nothing of the one before.
        known = [m for m in contexts[0].models.get_all() if m.provider == "anthropic"]
        assert [(m.id, m.base_url) for m in known] == [
            ("own", "https://api.anthropic.com")
        ]


async def test_the_last_registration_of_a_name_keeps_no_key_of_another(
    server: FakeServer,
) -> None:
    def second(pi: ExtensionAPI) -> None:
        pi.register_provider("acme", {"baseUrl": f"{server.url}/v1"})

    server.reply(*openai_reply("Hello"))
    await ask(compatible("http://127.0.0.1:1", "openai-responses"), second)
    assert "authorization" not in server.requests[0].headers
    assert KEY not in str(server.requests[0].headers)


async def test_an_extension_that_fails_to_load_adds_no_provider() -> None:
    def broken(pi: ExtensionAPI) -> None:
        compatible("http://127.0.0.1:1", "openai-completions")(pi)
        raise ValueError("Broken")

    errors: list[ExtensionError] = []
    with pytest.raises(ModelNotFoundError, match="Model 'acme/one' is not known"):
        await create_agent_session(
            model="acme/one", extensions=[broken], on_extension_error=errors.append
        )
    assert len(errors) == 1


async def nothing(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
    yield {"type": "done", "reason": "stop"}


@pytest.mark.parametrize(
    ("name", "config", "stream", "words"),
    [
        ("", {}, None, "needs a name"),
        ("acme", {}, None, "acme.baseUrl must be an address"),
        ("acme", {"baseUrl": "http://a", "headers": {}}, None, "cannot have headers"),
        ("acme", {"baseUrl": "http://a", "api": "other"}, None, "acme.api must be"),
        ("acme", {"baseUrl": "http://a", "apiKey": KEY}, None, "must name an environ"),
        ("acme", {"baseUrl": "http://a", "models": [{}]}, None, 'needs an "id"'),
        ("acme", {}, nothing, "must name the protocol"),
        ("acme", {"api": "acme"}, 5, "must be a function"),
        ("anthropic", {"api": "openai-responses"}, None, "anthropic.api must be"),
    ],
)
async def test_wrong_registrations_are_refused(
    name: str, config: dict[str, Any], stream: Any, words: str
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        pi.register_provider(name, config, stream_simple=stream)

    async with talk(extension) as it:
        (error,) = it.errors
        assert isinstance(error.__cause__, SettingsError | TypeError)
        assert words in str(error)
        assert KEY not in str(error)


async def test_a_protocol_of_its_own(server: FakeServer) -> None:
    requests: list[StreamRequest] = []
    counts: Any = {"input": 1000, "output": 10}

    async def stream(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
        requests.append(request)
        payload = await request.on_payload({"count": len(request.messages)})
        yield {"type": "usage", "usage": counts}
        if payload["count"] > 1:
            assert payload["seen"]
            yield {"type": "text_delta", "delta": "Do"}
            yield {"type": "text_delta", "delta": "ne", "signature": "s2"}
            yield {"type": "text_delta", "delta": "!"}
            yield {"type": "done", "reason": "stop"}
            return
        yield {"type": "thinking_delta", "delta": "H"}
        yield {"type": "thinking_delta", "delta": "m", "signature": "s1"}
        call: Any = {"type": "toolCall", "id": "call:1", "name": "bash"}
        yield {
            "type": "toolcall_end",
            "toolCall": {**call, "arguments": {"command": "echo hi"}},
        }
        yield {"type": "done", "reason": "toolUse"}

    def watch(pi: ExtensionAPI) -> None:
        @pi.on("before_provider_request")
        def change(event: Any, ctx: ExtensionContext) -> dict[str, Any]:
            return {**event["payload"], "seen": True}

    answer, seen, found = await ask(acme(stream), watch)
    assert (answer["api"], answer["provider"]) == ("acme-chat", "acme")
    assert answer["content"] == [
        {"type": "text", "text": "Done", "textSignature": "s2"},
        {"type": "text", "text": "!"},
    ]
    assert answer["usage"]["totalTokens"] == 1010
    assert answer["usage"]["cost"]["total"] == pytest.approx(0.00102)
    first, second = requests
    assert first.api_key == KEY
    assert KEY not in repr(first)
    assert "You are a coding assistant" in first.system_prompt
    assert {tool["name"] for tool in first.tools} >= {"bash", "read"}
    assert first.signal.cancelled
    # The model gets back what it sent, with its own signature and ID.
    _, sent, result = second.messages
    assert sent["role"] == "assistant"
    assert sent["content"][0] == {
        "type": "thinking",
        "thinking": "Hm",
        "thinkingSignature": "s1",
    }
    assert result["role"] == "toolResult"
    assert (result["toolCallId"], result["isError"]) == ("call:1", False)
    updates = [e for e in seen if e["type"] == "message_update"]
    assert [e["assistantMessageEvent"]["contentIndex"] for e in updates] == [0, 0, 1]
    assert outline(found)[-4:] == ["user", "toolUse", "toolResult", "stop"]
    assert not server.requests


async def test_an_event_can_be_used_again() -> None:
    async def stream(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
        if len(request.messages) > 1:
            yield {"type": "done", "reason": "stop"}
            return
        delta: Any = {"type": "text_delta", "delta": ""}
        for letter in "abcdef":
            delta["delta"] = letter
            yield delta
        call: Any = {"type": "toolCall", "id": "1", "name": "none", "arguments": {}}
        call["arguments"]["list"] = [1]
        yield {"type": "toolcall_end", "toolCall": call}
        call["arguments"]["list"].append(2)
        yield {"type": "done", "reason": "stop"}

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("message_update")
        async def slow(event: Any, ctx: ExtensionContext) -> None:
            for _ in range(20):
                await asyncio.sleep(0)

    _, _, found = await ask(acme(stream), extension)
    answers = [e["message"] for e in found if e["type"] == "message"]
    text, call = next(m["content"] for m in answers if m["role"] == "assistant")
    assert text["type"] == "text"
    assert text["text"] == "abcdef"
    assert call["type"] == "toolCall"
    assert call["arguments"] == {"list": [1]}


async def test_the_stream_function_gets_copies(server: FakeServer) -> None:
    def adapted(message: UserMessage | AssistantMessage | ToolResultMessage) -> str:
        for block in message["content"]:
            if block["type"] == "text":
                block["text"] = f"<{block['text']}>"
        return "".join(b["text"] for b in message["content"] if b["type"] == "text")

    sent: list[list[str]] = []

    async def stream(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
        sent.append([adapted(message) for message in request.messages])
        for tool in request.tools:
            tool["parameters"].pop("properties")
        yield {"type": "done", "reason": "stop"}

    async with await create_agent_session(
        model="acme/one", extensions=[acme(stream)]
    ) as session:
        await session.prompt("Hi")
        await session.prompt("More")
        first = session.messages[1]
        assert first["role"] == "user"
        assert first["content"][0].get("text") == "Hi"
    assert sent[-1] == ["<Hi>", "", "<More>"]
    server.reply(*anthropic_reply("Hello"))
    async with talk() as it:
        await it.session.prompt("Hi")
    for tool in server.requests[0].body["tools"]:
        assert tool["input_schema"]["properties"]


@pytest.mark.parametrize("model", ["anthropic/claude-opus-5-6", "acme/one"])
async def test_request_handlers_get_two_seconds_after_an_interrupt(model: str) -> None:
    async def stream(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
        await request.on_payload({})
        yield {"type": "text_delta", "delta": "never"}

    waiting = asyncio.Event()
    order: list[str] = []

    def watch(pi: ExtensionAPI) -> None:
        @pi.on("before_provider_request")
        async def slow(event: Any, ctx: ExtensionContext) -> None:
            waiting.set()
            await ctx.signal.wait()
            await asyncio.sleep(0.3)
            order.append("handler")

    async with await create_agent_session(
        model=model, extensions=[acme(stream), watch]
    ) as session:
        run = asyncio.create_task(session.prompt("Hi"))
        await waiting.wait()
        await session.abort()
        order.append("settled")
        await run
        answer = session.messages[-1]
        assert answer["role"] == "assistant"
        assert (answer["stopReason"], answer["content"]) == ("aborted", [])
    assert order == ["handler", "settled"]


@pytest.mark.parametrize("last", [{"type": "nonsense"}, {"type": "done"}])
async def test_a_function_that_goes_on_is_ended(last: Any) -> None:
    ended = asyncio.Event()

    async def stream(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
        try:
            yield event({**last, **({"reason": "stop"} if len(last) == 1 else {})})
            await asyncio.Event().wait()
        finally:
            ended.set()

    seen: list[bool] = []
    async with await create_agent_session(
        model="acme/one", extensions=[acme(stream)]
    ) as session:

        def listener(event: AgentEvent) -> None:
            if event["type"] == "message_end":
                seen.append(ended.is_set())

        session.subscribe(listener)
        await session.prompt("Hi")
        # A finished one has a moment to end by itself, and is cancelled after that.
        assert seen[-1] == (last["type"] == "nonsense")
        await asyncio.wait_for(ended.wait(), 1)


async def test_a_wrong_model_ends_what_extensions_have_begun() -> None:
    ended: list[bool] = []
    apis: list[ExtensionAPI] = []

    async def extension(pi: ExtensionAPI) -> None:
        async def work(data: Any) -> None:
            try:
                await asyncio.Event().wait()
            finally:
                ended.append(True)

        apis.append(pi)
        pi.events.on("go", work)
        pi.events.emit("go")
        await asyncio.sleep(0.01)

    with pytest.raises(ModelNotFoundError):
        await create_agent_session(model="nobody/1", extensions=[extension])
    assert ended == [True]
    with pytest.raises(SessionClosedError):
        apis[0].events.emit("go")


async def test_a_completion_asks_the_provider_and_not_the_address_of_the_model(
    server: FakeServer,
) -> None:
    server.reply(*anthropic_reply("Hello"))
    answers: list[AssistantMessage] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        async def ask(event: Any, ctx: ExtensionContext) -> None:
            model = ctx.models.find("anthropic/claude-opus-5-6")
            other = replace(
                model, api="openai-completions", base_url=f"{server.url}/elsewhere"
            )
            answers.append(await ctx.models.complete(other, "Hi"))

    async with talk(extension) as it:
        assert not it.errors
    assert [request.path for request in server.requests] == ["/v1/messages"]
    assert answers[0]["provider"] == "anthropic"


async def test_tool_calls_of_a_completion_have_ids_of_their_own() -> None:
    call: Any = {"type": "toolCall", "id": "same", "name": "a", "arguments": {}}

    async def stream(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
        yield {"type": "toolcall_end", "toolCall": call}
        yield {"type": "toolcall_end", "toolCall": call}
        yield {"type": "done", "reason": "toolUse"}

    answers: list[AssistantMessage] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        async def ask(event: Any, ctx: ExtensionContext) -> None:
            answers.append(await ctx.models.complete("acme/one", "Hi"))

    async with talk(acme(stream), extension) as it:
        assert not it.errors
    ids = [b["id"] for b in answers[0]["content"] if b["type"] == "toolCall"]
    assert len(set(ids)) == 2


async def test_a_refusal_shows_what_the_server_said() -> None:
    async def stream(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
        response = httpx.Response(400, request=httpx.Request("GET", "http://a"))
        raise httpx.HTTPStatusError(
            "400: at most 500 tokens", request=response.request, response=response
        )
        yield {"type": "done", "reason": "stop"}

    answer, _, found = await ask(acme(stream))
    # There is no baseUrl to check, and a 500 in the text is no failure of the server.
    assert answer.get("errorMessage") == (
        "The request to acme failed: HTTPStatusError: 400: at most 500 tokens. Check "
        "the model."
    )
    assert outline(found)[-1:] == ["error"]
    assert "context_edit" not in outline(found)


def event(value: Any) -> StreamEvent:
    return value


async def early(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
    yield {"type": "text_delta", "delta": "Half"}


async def busy(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
    yield {"type": "text_delta", "delta": "Half"}
    raise RuntimeError(f"503 for key {request.api_key}, at ?key=sk-acme%2F%2B1")


async def refused(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
    yield {"type": "text_delta", "delta": "Half"}
    response = httpx.Response(401, request=httpx.Request("GET", "http://a/500"))
    response.raise_for_status()


async def misspelt(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
    yield {"type": "text_delta", "delta": "Half"}
    yield event({"type": "text_delta", "text": request.api_key})


async def unknown(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
    yield {"type": "text_delta", "delta": "Half"}
    yield event(None)


async def negative(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
    yield {"type": "text_delta", "delta": "Half"}
    yield {"type": "usage", "usage": {"input": -1}}


async def exits(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
    yield {"type": "text_delta", "delta": "Half"}
    raise SystemExit(3)


async def cancels(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
    yield {"type": "text_delta", "delta": "Half"}
    task = asyncio.current_task()
    assert task
    task.cancel()
    await asyncio.sleep(0)


async def hangs(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
    yield {"type": "text_delta", "delta": "Half"}
    await asyncio.Event().wait()


async def no_generator(request: StreamRequest) -> str:
    return "Half"


@pytest.mark.parametrize(
    ("stream", "words", "attempts"),
    [
        (early, "The acme stream ended before the reply did.", 4),
        (busy, "503 for key [API key], at ?key=[API key]", 4),
        (hangs, "acme sent nothing for 0.05 seconds.", 4),
        (refused, "Check the key in ACME_KEY", 1),
        (misspelt, "no event of a stream: text_delta.delta: Field required", 1),
        (unknown, "yielded None", 1),
        (negative, "greater than or equal to 0", 1),
        (exits, "it tried to exit with status 3", 1),
        (cancels, "The acme stream ended before the reply did.", 4),
        (no_generator, "must be an async generator", 1),
    ],
)
async def test_failures_end_like_those_of_built_in_providers(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    stream: Any,
    words: str,
    attempts: int,
) -> None:
    monkeypatch.setattr("ppi._custom.SILENCE_SECONDS", 0.05)
    answer, seen, found = await ask(acme(stream))
    assert answer["stopReason"] == "error"
    assert words in answer.get("errorMessage", "")
    text = [] if stream is no_generator else [{"type": "text", "text": "Half"}]
    assert answer["content"] == text
    retried = ["error", "context_edit"] * (attempts - 1)
    assert outline(found)[-2 * attempts :] == ["user", *retried, "error"]
    assert KEY not in json.dumps([seen, found]) + caplog.text


async def test_an_interrupted_stream_that_does_not_stop() -> None:
    reached = asyncio.Event()

    async def deaf(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
        yield {"type": "usage", "usage": {"input": 1000}}
        yield {"type": "text_delta", "delta": "Half"}
        while not request.signal.cancelled:
            reached.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                yield {"type": "text_delta", "delta": "too late"}

    async with await create_agent_session(
        model="acme/one", extensions=[acme(deaf)]
    ) as session:
        run = asyncio.create_task(session.prompt("Hi"))
        await reached.wait()
        start = time.monotonic()
        await session.abort()
        await run
        assert time.monotonic() - start < 1
        assert session.session_file
        found = entries(session.session_file)
    message = found[-1]["message"]
    assert (message["stopReason"], message["content"][0]["text"]) == ("aborted", "Half")
    assert message["usage"]["input"] == 1000


async def test_a_session_goes_on_with_a_registered_model(server: FakeServer) -> None:
    extension = compatible(f"{server.url}/v1", "openai-completions")
    server.reply(*openai_reply("One"))
    server.reply(*openai_reply("Two"))
    async with await create_agent_session(
        model="acme/one", extensions=[extension]
    ) as session:
        await session.prompt("Hi")
        path = session.session_file
    async with await create_agent_session(
        session_file=path, extensions=[extension]
    ) as session:
        assert session.model.cost == COST
        await session.prompt("More")
        assert session.last_assistant_text == "Two"
    with pytest.raises(ModelNotFoundError, match="cannot go on with its own model"):
        await create_agent_session(session_file=path)
    result = run("-c", "-p", "More")
    assert result.returncode == 1
    assert "or by an extension: load it with -e" in result.stderr


async def test_the_default_model_can_need_an_extension() -> None:
    settings = {"defaultProvider": "acme", "defaultModel": "one"}
    with pytest.raises(SettingsError, match="or by an extension: load it with -e"):
        await create_agent_session(settings=settings)


async def test_the_model_can_be_set_during_a_run(server: FakeServer) -> None:
    server.reply(*anthropic_tools(("switch", {})))
    server.reply(*openai_reply("From acme"))
    errors: list[Exception] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("message_start")
        def choose(event: Any, ctx: ExtensionContext) -> None:
            if event["message"]["role"] == "assistant" and len(server.requests) == 1:
                pi.set_model(ctx.models.find("acme/one"))

        @pi.register_tool
        async def switch(ctx: ToolContext) -> str:
            """Fail to switch."""
            for name in ("nobody/1", "openai/gpt-6-luna"):
                try:
                    pi.set_model(name)
                except (ModelNotFoundError, APIKeyError) as error:
                    errors.append(error)
            return ctx.model.id

    async with talk(
        compatible(f"{server.url}/v1", "openai-completions"), extension
    ) as it:
        await it.session.prompt("Go")
        assert not it.errors
        assert it.session.last_assistant_text == "From acme"
        kinds = outline(it.entries)
        answers = [m for m in it.session.messages if m["role"] == "assistant"]
        assert [m["provider"] for m in answers] == ["anthropic", "acme"]
        assert it.said[-2] == ("toolResult", "one")
    assert [type(error) for error in errors] == [ModelNotFoundError, APIKeyError]
    assert kinds[-5:] == [
        *("model_change", "thinking_level_change", "toolUse", "toolResult", "stop")
    ]
    first, second = server.requests
    assert first.headers["x-api-key"] == "dummy-key"
    assert second.headers["authorization"] == f"Bearer {KEY}"


async def test_a_provider_can_be_registered_later(server: FakeServer) -> None:
    server.reply(*openai_reply("Old"))
    server.reply(*openai_reply("New"))

    def extension(pi: ExtensionAPI) -> None:
        compatible(f"{server.url}/old", "openai-completions")(pi)

        @pi.on("message_start")
        def again(event: Any, ctx: ExtensionContext) -> None:
            if event["message"]["role"] == "assistant" and len(server.requests) == 1:
                compatible(f"{server.url}/new", "openai-completions")(pi)

        @pi.on("session_start")
        def start(event: Any, ctx: ExtensionContext) -> None:
            pi.set_model("acme/one")

    async with talk(extension) as it:
        await it.session.prompt("Hi")
        await it.session.prompt("More")
        assert not it.errors
    paths = [request.path for request in server.requests]
    assert paths == ["/old/chat/completions", "/new/chat/completions"]


def record(answer: AssistantMessage, note: str) -> Any:
    names = ("provider", "model", "usage")
    return {"kind": "test", "note": note, **{name: answer[name] for name in names}}


async def test_a_completion_counts_but_is_no_part_of_the_conversation(
    server: FakeServer, tmp_path: Path, pi: tuple[Path, Path]
) -> None:
    broken = [MESSAGE_START, *anthropic_text(0, "Half")]
    server.reply(*anthropic_reply("Summary"))
    server.reply(*broken)
    server.reply(*anthropic_reply("Hello"))
    answers: list[AssistantMessage] = []

    def extension(api: ExtensionAPI) -> None:
        @api.on("before_agent_start")
        async def sum_up(event: Any, ctx: ExtensionContext) -> None:
            for text in ("Sum up", "Again"):
                answer = await ctx.models.complete(
                    ctx.model, text, system_prompt="Be brief."
                )
                answers.append(answer)
                api.append_usage(record(answer, text))

        @api.on("before_provider_request")
        def seen(event: Any, ctx: ExtensionContext) -> None:
            event["payload"]["metadata"] = {"seen": True}

    async with talk(extension) as it:
        await it.session.prompt("Hi")
        assert not it.errors
        assert it.session.session_file
        path, usage = it.session.session_file, it.session.usage
        assert it.said == [("user", "Hi"), ("assistant", "Hello")]
        found = it.entries
    assert [a["stopReason"] for a in answers] == ["stop", "error"]
    body = server.requests[0].body
    assert body["system"] == "Be brief."
    assert not {"tools", "metadata"} & body.keys()
    assert "metadata" in server.requests[2].body
    # The failed one has the output that was reported before it broke off.
    assert usage["input"] == 3 * 25
    assert usage["output"] == 15 + 1 + 15
    spent = [entry for entry in found if entry["type"] == "usage"]
    assert [(e["kind"], e["note"]) for e in spent] == [
        ("test", "Sum up"),
        ("test", "Again"),
    ]
    async with await create_agent_session(session_file=path) as session:
        assert session.usage == usage

    server.reply(*anthropic_reply("Welcome"))
    theirs = tmp_path / "copy.jsonl"
    theirs.write_bytes(path.read_bytes())
    args = (*pi, tmp_path / "project", server, "--session", str(theirs), "-p", "Pi")
    assert await asyncio.to_thread(run_pi, *args) == "Welcome\n"
    assert asked(server, -1) == ["Hi", "Pi"]


async def interrupted_tool(
    server: FakeServer, model: str, *extensions: Callable[[ExtensionAPI], None]
) -> Usage:
    """Abort while a tool waits for a completion, whose usage it then reports."""
    waiting = asyncio.Event()

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def think(ctx: ToolContext) -> str:
            """Ask another model."""
            waiting.set()
            answer = await ctx.models.complete(model, "Think")
            assert answer["stopReason"] == "aborted"
            pi.append_usage(record(answer, "aborted"))
            return "Never mind"

    async with talk(*extensions, extension) as it:
        run = asyncio.create_task(it.session.prompt("Go"))
        await waiting.wait()
        await until(lambda: len(server.requests) > 1 or model == "acme/one")
        await asyncio.sleep(0.05)
        start = time.monotonic()
        await it.session.abort()
        await run
        assert time.monotonic() - start < 1
        assert not it.errors
        assert it.said[-2] == ("toolResult", "Never mind")
        return it.session.usage


async def test_an_interrupted_completion_reports_its_usage(server: FakeServer) -> None:
    async def slow(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
        yield {"type": "usage", "usage": {"input": 1000}}
        await asyncio.Event().wait()

    server.reply(*anthropic_tools(("think", {})))
    usage = await interrupted_tool(server, "acme/one", acme(slow))
    assert usage["input"] == 1025


async def test_an_interrupted_completion_of_a_built_in_provider(
    server: FakeServer,
) -> None:
    barrier = Barrier()
    server.reply(*anthropic_tools(("think", {})))
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    usage = await interrupted_tool(server, "anthropic/claude-haiku-5-5")
    barrier.release()
    assert usage["input"] == 50


async def test_a_completion_ends_with_the_session() -> None:
    ended = asyncio.Event()
    waiting = asyncio.Event()
    tasks = []

    async def slow(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
        waiting.set()
        try:
            await asyncio.Event().wait()
        finally:
            ended.set()
        yield {"type": "done", "reason": "stop"}

    contexts: list[ExtensionContext] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        def start(event: Any, ctx: ExtensionContext) -> None:
            contexts.append(ctx)
            tasks.append(asyncio.create_task(ctx.models.complete("acme/one", "Hi")))

    async with talk(acme(slow), extension):
        await waiting.wait()
    assert ended.is_set()
    assert (await tasks[0])["stopReason"] == "aborted"
    with pytest.raises(Exception, match="is closed"):
        await contexts[0].models.complete("acme/one", "Hi")


async def test_wrong_arguments_of_model_calls(server: FakeServer) -> None:
    contexts: list[tuple[ExtensionAPI, ExtensionContext]] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        def start(event: Any, ctx: ExtensionContext) -> None:
            contexts.append((pi, ctx))

    async with talk(extension) as it:
        pi, ctx = contexts[0]
        with pytest.raises(TypeError, match="not messages"):
            await ctx.models.complete(ctx.model, cast(Any, [{"role": "system"}]))
        with pytest.raises(TypeError, match="not tools"):
            await ctx.models.complete(ctx.model, "Hi", tools=cast(Any, [{"name": 5}]))
        with pytest.raises(APIKeyError):
            await ctx.models.complete("openai/gpt-6-luna", "Hi")
        with pytest.raises(ValueError, match="thinking_level must be one of"):
            level = cast(Any, "silly")
            await ctx.models.complete(ctx.model, "Hi", thinking_level=level)
        with pytest.raises(TypeError, match="system_prompt must be text"):
            await ctx.models.complete(ctx.model, "Hi", system_prompt=cast(Any, 5))
        spent = it.session.usage
        good = {"kind": "x", "provider": "a", "model": "b", "usage": spent}
        for change in ({"usage": {}}, {"kind": 5}, {"usage": {**spent, "input": -1}}):
            with pytest.raises((TypeError, ValueError), match="not a usage record"):
                pi.append_usage(cast(Any, {**good, **change}))
        assert it.session.usage == spent
    assert not server.requests


EXTENSION = f"""
import asyncio
import os
from ppi import ExtensionAPI

async def stream(request):
    yield {{"type": "usage", "usage": {{"input": 1000}}}}
    yield {{"type": "text_delta", "delta": "Hel"}}
    if os.environ.get("HANG"):
        while True:
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                pass
    yield {{"type": "text_delta", "delta": "lo"}}
    yield {{"type": "done", "reason": "stop"}}

def extension(pi: ExtensionAPI) -> None:
    config = {{"api": "acme-chat", "apiKey": "$ACME_KEY",
        "models": [{{"id": "one", "cost": {COST!r}}}]}}
    pi.register_provider("acme", config, stream_simple=stream)
"""


def test_the_command_uses_a_registered_provider() -> None:
    write("acme.py", EXTENSION)
    result = run("-e", "acme.py", "--model", "acme/one", "--usage", "-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Hello\n")
    assert "1,000" in result.stderr
    assert "Warning" not in result.stderr
    switch = """
    @pi.on("agent_start")
    def switch(event, ctx) -> None:
        pi.set_model("acme/other")
"""
    write("switch.py", EXTENSION + switch)
    result = run("-e", "switch.py", "--model", "acme/one", "-p", "Hi")
    assert result.returncode == 0
    assert result.stderr.count("the prices of acme/other are not known") == 1
    result = run("-e", "acme.py", "--model", "acmee/one", "-p", "Hi")
    assert result.returncode == 1
    assert "Model 'acmee/one' is not known" in result.stderr


def test_ctrl_c_ends_a_stream_that_hangs(monkeypatch: pytest.MonkeyPatch) -> None:
    write("acme.py", EXTENSION)
    monkeypatch.setenv("HANG", "1")
    command = (PPI, "-e", "acme.py", "--model", "acme/one", "-p", "Hi")
    with started(*command) as process:
        assert process.stdout
        assert process.stdout.read(3) == b"Hel"
        start = time.monotonic()
        process.send_signal(signal.SIGINT)
        assert process.wait(5) == -signal.SIGINT
        assert time.monotonic() - start < 2
    (path,) = (Path.home() / ".ppi" / "sessions").rglob("*.jsonl")
    message = entries(path)[-1]["message"]
    assert (message["stopReason"], message["usage"]["input"]) == ("aborted", 1000)
