"""Events of the session, the agent and the requests, and what extensions do in them."""

import asyncio
import json
import os
import signal
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast

import pytest
from fake_server import (
    MESSAGE_START,
    Barrier,
    FakeServer,
    anthropic_reply,
    anthropic_text,
    anthropic_tools,
)
from real_pi import run_pi
from test_abort import started
from test_cli import PPI, run
from test_extensions import fail, ran, write
from test_queue import asked

from ppi import (
    AgentEvent,
    AgentSession,
    BeforeAgentStartEvent,
    BeforeAgentStartResult,
    BeforeProviderRequestEvent,
    ContextEvent,
    ContextReplacement,
    ExtensionAPI,
    ExtensionContext,
    ExtensionError,
    InputDecision,
    InputEvent,
    MessageEnd,
    MessageReplacement,
    PpiError,
    SessionBusyError,
    SessionClosedError,
    SessionFileError,
    ToolContext,
    create_agent_session,
    fork_session,
)
from ppi._extensions import EVENTS


class Talk:
    """A session with one extension, and what became of it."""

    def __init__(self, session: AgentSession, errors: list[ExtensionError]) -> None:
        self.session = session
        self.errors = errors
        self.events: list[AgentEvent] = []
        session.subscribe(self.events.append)

    @property
    def entries(self) -> list[dict[str, Any]]:
        assert self.session.session_file
        return entries(self.session.session_file)

    @property
    def said(self) -> list[tuple[str, str]]:
        """What the file holds of the conversation, without the system messages."""
        return said(self.entries)


def entries(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def said(entries: list[dict[str, Any]]) -> list[tuple[str, str]]:
    result = []
    for entry in entries:
        message = entry.get("message", entry)
        if "content" in message and message.get("role") != "system":
            texts = [block.get("text", "") for block in message["content"]]
            result.append((message.get("role", entry["type"]), "".join(texts)))
    return result


@asynccontextmanager
async def talk(
    *extensions: Callable[[ExtensionAPI], None], file: Path | None = None
) -> AsyncGenerator[Talk]:
    errors: list[ExtensionError] = []
    async with await create_agent_session(
        extensions=extensions, on_extension_error=errors.append, session_file=file
    ) as session:
        yield Talk(session, errors)


def message(content: str = "Note", **more: Any) -> Any:
    return {"customType": "note", "content": content, "display": True, **more}


async def until(is_done: Callable[[], object]) -> None:
    async with asyncio.timeout(5):
        while not is_done():  # noqa: ASYNC110, it asks files and the server
            await asyncio.sleep(0.01)


async def test_events_come_in_order_and_before_the_subscribers(
    server: FakeServer,
) -> None:
    server.reply(*anthropic_tools(("bash", {"command": "echo hi"})))
    server.reply(*anthropic_reply("Done"))
    seen: list[Any] = []

    def extension(pi: ExtensionAPI) -> None:
        for name in EVENTS:

            async def note(event: Any, ctx: ExtensionContext) -> None:
                await asyncio.sleep(0)
                seen.append(event)

            pi.on(cast(Any, name))(note)

    async with talk(extension) as it:
        it.session.subscribe(lambda event: seen.append(event["type"].upper()))
        await it.session.prompt("Go")
    assert not it.errors
    names = [event if isinstance(event, str) else event["type"] for event in seen]
    told = {name for name in names if name.isupper()}
    # Each one is told once to both, to the extension first.
    for index, name in enumerate(names):
        if name.upper() in told and not name.isupper():
            assert names[index + 1] == name.upper()
    message = ["message_start", "message_end"]
    answer = ["context", "before_provider_request", "message_start"]
    assert [name for name in names if not name.isupper()] == [
        *("session_start", "input", "before_agent_start", "agent_start"),
        *("turn_start", *message, *message, *answer, "message_end"),
        *("tool_execution_start", "tool_call", "tool_result"),
        *("tool_execution_end", *message, "turn_end"),
        *("turn_start", *answer, "message_update", "message_end", "turn_end"),
        *("agent_end", "agent_settled", "session_shutdown"),
    ]
    events = [event for event in seen if not isinstance(event, str)]
    assert (events[0]["reason"], events[-1]["reason"]) == ("startup", "quit")
    turns = [event for event in events if event["type"].startswith("turn_")]
    assert [event["turnIndex"] for event in turns] == [0, 0, 1, 1]
    assert turns[0]["timestamp"] <= turns[2]["timestamp"]


async def test_input_is_changed_or_taken_care_of(server: FakeServer) -> None:
    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))
    seen: list[InputEvent] = []

    def first(pi: ExtensionAPI) -> None:
        pi.on("input")(fail)

        @pi.on("input")
        async def change(event: InputEvent, ctx: ExtensionContext) -> InputDecision:
            seen.append(event)
            if event["text"] == "/review":
                pi.send_user_message("Review it")
                return {"action": "handled"}
            if event["text"] == "/quiet":
                return {"action": "handled"}
            return {"action": "transform", "text": event["text"] + "!"}

    def second(pi: ExtensionAPI) -> None:
        @pi.on("input")
        def look(event: InputEvent, ctx: ExtensionContext) -> None:
            seen.append(event)

    async with talk(first, second) as it:
        await it.session.prompt("/quiet")
        assert not it.session.messages
        await it.session.prompt("Go")
        await it.session.prompt("/review")
    assert it.said == [
        *(("user", "Go!"), ("assistant", "One")),
        *(("user", "Review it!"), ("assistant", "Two")),
    ]
    assert [(event["text"], event["source"]) for event in seen] == [
        ("/quiet", "interactive"),
        *(("Go", "interactive"), ("Go!", "interactive")),
        *(("/review", "interactive"), ("Review it", "extension")),
        ("Review it!", "extension"),
    ]
    assert {error.event for error in it.errors} == {"input"}


async def test_before_agent_start_adds_messages_and_replaces_the_prompt(
    server: FakeServer,
) -> None:
    server.reply(*anthropic_tools(("bash", {"command": "true"})))
    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))
    prompts: list[str] = []

    def extension(name: str) -> Callable[[ExtensionAPI], None]:
        def extension(pi: ExtensionAPI) -> None:
            @pi.on("before_agent_start")
            def add(
                event: BeforeAgentStartEvent, ctx: ExtensionContext
            ) -> BeforeAgentStartResult | None:
                prompts.append(event["systemPrompt"])
                if event.get("prompt") == "Plain":
                    return None
                assert event["messageType"] == "user"
                return {
                    "message": message(name, details={"a": 1}),
                    "systemPrompt": event["systemPrompt"] + name,
                }

        return extension

    async with talk(extension("A"), extension("B")) as it:
        await it.session.prompt("Go")
        await it.session.prompt("Plain")
    assert not it.errors
    first, second, third = [request.body["system"] for request in server.requests]
    assert prompts[0].startswith("You are a coding assistant running inside ppi")
    assert prompts[1] == prompts[0] + "A"
    assert first == second == prompts[0] + "AB"
    assert third == prompts[0] == prompts[2]
    assert asked(server, 0) == ["Go", "A", "B"]
    # The file has the prompt as it was, and the messages.
    texts = json.dumps(it.entries)
    assert "AB" not in texts
    customs = [entry for entry in it.entries if entry["type"] == "custom_message"]
    assert [entry["details"] for entry in customs] == [{"a": 1}] * 2
    assert it.said[:3] == [("user", "Go"), *(("custom_message", x) for x in "AB")]


async def test_message_end_replaces_what_is_saved_and_sent(server: FakeServer) -> None:
    server.reply(*anthropic_tools(("bash", {"command": "echo secret"})))
    server.reply(*anthropic_reply("The secret"))
    server.reply(*anthropic_reply("Bye"))

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("message_end")
        def redact(event: MessageEnd, ctx: ExtensionContext) -> MessageReplacement:
            text = json.dumps(event["message"]).replace("secret", "***")
            return {"message": json.loads(text)}

    async with talk(extension) as it:
        await it.session.prompt("Tell the secret")
        await it.session.prompt("Again")
        assert it.session.last_assistant_text == "Bye"
        assert "secret" not in json.dumps(it.session.messages)
    assert not it.errors
    assert "secret" not in it.session.session_file.read_text("utf-8")  # ty: ignore
    for request in server.requests[1:]:
        assert "secret" not in json.dumps(request.body["messages"])
    # Subscribers hear of what counts.
    ends = [
        event for event in it.events if event["type"] in ("message_end", "turn_end")
    ]
    assert "secret" not in json.dumps(ends)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (
            {"role": "custom", "customType": "x", "display": True},
            'the new message has another "role"',
        ),
        ({"content": "text"}, "content"),
        ({"content": [{"type": "text", "text": 1}]}, "text: Input should be"),
    ],
)
async def test_message_that_cannot_be_used_is_reported_and_not_taken(
    server: FakeServer, change: dict[str, Any], problem: str
) -> None:
    server.reply(*anthropic_reply("One"))

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("message_end")
        def replace(event: MessageEnd, ctx: ExtensionContext) -> Any:
            if event["message"]["role"] == "user":
                return {"message": {**event["message"], **change}}
            return None

    async with talk(extension) as it:
        await it.session.prompt("Go")
    (error,) = it.errors
    assert error.event == "message_end"
    assert problem in str(error)
    assert it.said == [("user", "Go"), ("assistant", "One")]


async def test_context_changes_only_the_request(server: FakeServer) -> None:
    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("context")
        def in_place(event: ContextEvent, ctx: ExtensionContext) -> None:
            assert all(message["role"] != "system" for message in event["messages"])
            cast(Any, event["messages"][0])["content"][0]["text"] = "Changed"

        pi.on("context")(fail)

        @pi.on("context")
        def returned(event: ContextEvent, ctx: ExtensionContext) -> ContextReplacement:
            return {"messages": [event["messages"][0], event["messages"][-1]]}

    async with talk(extension) as it:
        await it.session.prompt("a")
        await it.session.prompt("b")
    assert asked(server, 1) == ["Changed", "b"]
    assert len(server.requests[1].body["messages"]) == 2
    assert it.said == [
        *(("user", "a"), ("assistant", "One"), ("user", "b"), ("assistant", "Two"))
    ]
    assert [error.event for error in it.errors] == ["context", "context"]


async def test_context_handler_cannot_leave_a_call_without_its_result(
    server: FakeServer,
) -> None:
    server.reply(*anthropic_tools(("bash", {"command": "true"})))
    server.reply(*anthropic_reply("Done"))

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("context")
        def cut(event: ContextEvent, ctx: ExtensionContext) -> None:
            event["messages"] = event["messages"][:2]

    async with talk(extension) as it:
        await it.session.prompt("a")
    (result,) = server.requests[1].body["messages"][-1]["content"]
    assert (result["type"], result["is_error"]) == ("tool_result", True)
    assert not it.errors


async def test_before_provider_request_changes_the_body(server: FakeServer) -> None:
    server.reply(*anthropic_reply("One"))

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("before_provider_request")
        def in_place(event: BeforeProviderRequestEvent, ctx: ExtensionContext) -> None:
            event["payload"]["temperature"] = 0

        pi.on("before_provider_request")(fail)

        @pi.on("before_provider_request")
        async def returned(
            event: BeforeProviderRequestEvent, ctx: ExtensionContext
        ) -> dict[str, Any]:
            return {**event["payload"], "top_k": 5}

    async with talk(extension) as it:
        await it.session.prompt("a")
    body = server.requests[0].body
    assert (body["temperature"], body["top_k"]) == (0, 5)
    assert [error.event for error in it.errors] == ["before_provider_request"]


ABORTING = [
    *("input", "before_agent_start", "agent_start", "turn_start", "message_start"),
    *("message_end", "context", "before_provider_request", "message_update"),
    *("tool_execution_start", "tool_call", "tool_result", "turn_end"),
]


@pytest.mark.parametrize("name", ABORTING)
@pytest.mark.parametrize("continued", [False, True])
async def test_every_handler_can_abort(
    server: FakeServer, name: Any, continued: bool
) -> None:
    file = None
    if continued:
        server.reply(*anthropic_reply("Before"))
        async with talk() as it:
            await it.session.prompt("Hi")
            file = it.session.session_file
    text = anthropic_text(0, "Hello")
    server.reply(
        MESSAGE_START, *text, *anthropic_tools(("bash", {"command": "true"}))[1:]
    )
    server.reply(*anthropic_reply("Never"))
    settled: list[bool] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on(name)
        async def stop(event: Any, ctx: ExtensionContext) -> None:
            ctx.abort()
            assert ctx.signal.cancelled

        @pi.on("agent_settled")
        def note(event: Any, ctx: ExtensionContext) -> None:
            settled.append(event["aborted"])

    async with talk(extension, file=file) as it:
        async with asyncio.timeout(5):
            await it.session.prompt("Go")
        last = it.session.messages[-1]
        assert last["role"] == "assistant"
        assert last["stopReason"] == "aborted"
        assert settled == [True]
        # What is on disk is what the session holds.
        messages = [entry["message"] for entry in it.entries if "message" in entry]
        kept = [m for m in messages if m["role"] != "system"]
        assert kept == [m for m in it.session.messages if m["role"] != "system"]
    assert not it.errors


async def test_handler_that_hangs_ends_two_seconds_after_the_abort(
    server: FakeServer,
) -> None:
    server.reply(*anthropic_reply("One"))
    hangs = asyncio.Event()
    settled: list[Any] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("message_end")
        async def hang(event: MessageEnd, ctx: ExtensionContext) -> None:
            if event["message"]["role"] == "assistant":
                hangs.set()
                await asyncio.Event().wait()

        pi.on("agent_settled")(lambda event, ctx: settled.append(event))

    async with talk(extension) as it:
        prompt = asyncio.create_task(it.session.prompt("Go"))
        await hangs.wait()
        began = time.monotonic()
        await it.session.abort()
        assert 1.9 < time.monotonic() - began < 3
        await prompt
    # The answer was complete, and is kept as it was.
    assert it.said == [("user", "Go"), ("assistant", "One")]
    assert settled == [{"type": "agent_settled", "aborted": True}]
    assert it.events[-1] == settled[0]


async def test_failure_of_a_subscriber_wins_over_the_handlers(
    server: FakeServer,
) -> None:
    server.reply(*anthropic_reply("One"))

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("agent_start")
        def send(event: Any, ctx: ExtensionContext) -> None:
            pi.send_user_message("More", deliver_as="steer")

    async with talk(extension) as it:

        def listener(event: AgentEvent) -> None:
            if event["type"] == "queue_update":
                raise ZeroDivisionError("mine")

        it.session.subscribe(listener)
        with pytest.raises(ZeroDivisionError, match="mine"):
            await it.session.prompt("Go")
    # It is not the extension's fault.
    assert not it.errors


async def test_messages_are_delivered_as_asked(server: FakeServer) -> None:
    server.reply(*anthropic_tools(("work", {})))
    for text in ("Two", "Three", "Four", "Five"):
        server.reply(*anthropic_reply(text))

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def work() -> str:
            """Work."""
            pi.send_message(message("next turn"), deliver_as="nextTurn")
            pi.send_message(message("follow up"), deliver_as="followUp")
            pi.send_user_message("user follow up", deliver_as="followUp")
            pi.send_message(message("steer"))
            pi.send_message(message("silent"), trigger_turn=False)
            with pytest.raises(SessionBusyError, match="Pass deliver_as"):
                pi.send_user_message("Hm")
            return "worked"

    async with talk(extension) as it:
        await it.session.prompt("Go")
        assert it.said == [
            *(("user", "Go"), ("assistant", ""), ("toolResult", "worked")),
            *(("custom_message", "silent"), ("custom_message", "steer")),
            *(("assistant", "Two"), ("custom_message", "follow up")),
            *(
                ("assistant", "Three"),
                ("user", "user follow up"),
                ("assistant", "Four"),
            ),
        ]
        await it.session.prompt("More")
        assert it.said[-3:] == [
            *(("user", "More"), ("custom_message", "next turn"), ("assistant", "Five"))
        ]
    assert not it.errors
    # The user interface hears of all of them, but only the user's are its to give back.
    queues = [event for event in it.events if event["type"] == "queue_update"]
    assert {text for event in queues for text in event["followUp"]} == {
        "user follow up"
    }
    started = [
        event["message"]["customType"]
        for event in it.events
        if event["type"] == "message_start" and event["message"]["role"] == "custom"
    ]
    assert started == ["note"] * 4


async def test_messages_while_nothing_runs(server: FakeServer) -> None:
    apis: list[ExtensionAPI] = []
    for text in ("One", "Two", "Three", "Four"):
        server.reply(*anthropic_reply(text))
    async with talk(apis.append) as it:
        (pi,) = apis
        pi.append_entry("state", {"count": 1})
        pi.send_message(message("early"))
        # Nothing is saved before there is a conversation.
        assert not it.session.session_file.exists()  # ty: ignore
        await it.session.prompt("Go")
        assert asked(server, 0) == ["early", "Go"]
        pi.send_message(message("quiet"))
        assert it.said[-1] == ("custom_message", "quiet")
        pi.send_message(message("answer me"), trigger_turn=True)
        await until(lambda: it.events[-1]["type"] == "agent_settled")
        await until(lambda: it.said[-1] == ("assistant", "Two"))
        await it.session.abort()
        pi.send_user_message("and me")
        # The session is busy at once.
        with pytest.raises(SessionBusyError):
            await it.session.prompt("No")
        await until(lambda: it.said[-1] == ("assistant", "Three"))
    (entry,) = [entry for entry in it.entries if entry["type"] == "custom"]
    assert (entry["customType"], entry["data"]) == ("state", {"count": 1})
    assert not it.errors
    with pytest.raises(SessionClosedError):
        pi.append_entry("state")


async def test_messages_of_session_start_and_agent_settled(server: FakeServer) -> None:
    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))

    def extension(pi: ExtensionAPI) -> None:
        pi.on("session_start")(lambda event, ctx: pi.send_user_message("Start"))

        @pi.on("agent_settled")
        def again(event: Any, ctx: ExtensionContext) -> None:
            if len(server.requests) == 1:
                pi.send_user_message("Again")

    async with talk(extension) as it:
        # It has not begun yet, so that nothing is missed.
        assert not it.session.messages
        await until(lambda: len(it.said) == 4 if it.session.messages else False)
        await until(lambda: it.events[-1]["type"] == "agent_settled")
    assert [text for _, text in it.said] == ["Start", "One", "Again", "Two"]
    assert [e["type"] for e in it.events].count("agent_settled") == 2


async def test_failure_of_a_run_that_an_extension_started_is_reported(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    apis: list[ExtensionAPI] = []
    async with talk(apis.append) as it:
        monkeypatch.delenv("ANTHROPIC_API_KEY")
        apis[0].send_user_message("Go")
        (error,) = it.errors
        assert "ANTHROPIC_API_KEY" in str(error)
        assert error.event == "send_user_message"


async def test_actions_refuse_what_they_cannot_do(server: FakeServer) -> None:
    server.reply(*anthropic_tools(("threaded", {}), ("bash", {"command": "true"})))
    server.reply(*anthropic_reply("Done"))
    raised: list[Exception] = []
    apis: list[ExtensionAPI] = []

    def extension(pi: ExtensionAPI) -> None:
        apis.append(pi)
        with pytest.raises(PpiError, match="session_start"):
            pi.append_entry("x")

        @pi.register_tool
        def threaded(ctx: ToolContext) -> str:
            """Runs in a thread."""
            for action in (
                ctx.abort,
                lambda: pi.append_entry("x"),
                lambda: pi.events.emit("x"),
                pi.get_active_tools,
            ):
                try:
                    action()
                except PpiError as error:
                    raised.append(error)
            return "ok"

    async with talk(extension) as it:
        await it.session.prompt("Go")
        (pi,) = apis
        for action in (
            lambda: pi.send_message(cast(Any, {"content": "x"})),
            lambda: pi.send_message(message(details=object())),
            lambda: pi.send_user_message(cast(Any, 5)),
            lambda: pi.append_entry("x", {1, 2}),
            lambda: pi.set_active_tools("bash"),
        ):
            with pytest.raises(TypeError):
                action()
        for action in (
            lambda: pi.send_message(message(), deliver_as=cast(Any, "later")),
            lambda: pi.on(cast(Any, "nothing")),
        ):
            with pytest.raises(ValueError, match=r'nothing"|"nextTurn"'):
                action()
    assert len(raised) == 4
    assert all("another thread" in str(error) for error in raised)
    assert [role for role, _ in it.said][-1] == "assistant"
    for action in (
        lambda: pi.send_message(message()),
        lambda: pi.send_user_message("x"),
        lambda: pi.append_entry("x"),
        lambda: pi.events.emit("x"),
        lambda: pi.set_active_tools([]),
    ):
        with pytest.raises(SessionClosedError):
            action()
    with pytest.raises(SessionClosedError):
        await pi.exec("true")


async def test_active_tools_are_what_the_model_gets(server: FakeServer) -> None:
    server.reply(*anthropic_tools(("restrict", {}), ("bash", {"command": "echo ran"})))
    server.reply(*anthropic_tools(("bash", {"command": "echo no"}), first_id=5))
    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def restrict() -> str:
            """Restrict."""
            assert pi.get_active_tools()[:2] == ["read", "bash"]
            pi.set_active_tools(["read", "nothing", "restrict"])
            assert pi.get_active_tools() == ["read", "restrict"]
            pi.register_tool(lambda: "", name="late", description="Late.")
            assert pi.get_active_tools() == ["read", "restrict", "late"]
            return ""

    async with talk(extension) as it:
        await it.session.prompt("Go")
        file = it.session.session_file
    assert not it.errors
    names = [[t["name"] for t in r.body["tools"]] for r in server.requests]
    assert "bash" in names[0]
    assert names[1] == ["read", "restrict", "late"]
    assert "Use bash for" in server.requests[0].body["system"]
    assert "bash" not in server.requests[1].body["system"]
    results = [text for role, text in it.said if role == "toolResult"]
    # The reply that asked for it came from a model that had the tool.
    assert results[1] == "ran\n"
    assert results[2].startswith("Tool bash not found. Available tools: read,")
    change = [
        e["message"] for e in it.entries if "toolsRemoved" in e.get("message", {})
    ]
    assert {"name": "bash"} in change[0]["toolsRemoved"]
    # A continued session has the tools that are there now.
    async with talk(file=file) as it:
        await it.session.prompt("More")
    assert "bash" in [tool["name"] for tool in server.requests[-1].body["tools"]]


async def test_no_active_tools_at_all(server: FakeServer) -> None:
    server.reply(*anthropic_reply("One"))

    def extension(pi: ExtensionAPI) -> None:
        pi.on("session_start")(lambda event, ctx: pi.set_active_tools([]))

    async with talk(extension) as it:
        await it.session.prompt("Go")
    assert not it.errors
    assert not server.requests[0].body.get("tools")
    assert "(none)" in server.requests[0].body["system"]


async def test_extensions_talk_over_the_event_bus(server: FakeServer) -> None:
    heard: list[Any] = []
    apis: list[ExtensionAPI] = []

    def one(pi: ExtensionAPI) -> None:
        @pi.events.on("news")
        def listen(data: Any) -> None:
            heard.append(data)

        pi.events.on("news")(lambda data: 1 / 0)

        @pi.events.on("news")
        async def later(data: Any) -> None:
            await asyncio.sleep(0)
            heard.append("later")

    async with talk(one, apis.append) as it:
        data = object()
        apis[0].events.emit("news", data)
        apis[0].events.emit("nobody")
        assert heard == [data]
        await until(lambda: len(heard) == 2)
        (error,) = it.errors
        assert "ZeroDivisionError" in str(error)


async def test_exec_runs_a_program(server: FakeServer, tmp_path: Path) -> None:
    apis: list[ExtensionAPI] = []
    async with talk(apis.append):
        (pi,) = apis
        done = await pi.exec("sh", ["-c", "echo out; echo err >&2; pwd; exit 3"])
        assert (done.stdout, done.stderr) == (f"out\n{os.getcwd()}\n", "err\n")
        assert (done.code, done.killed, done.truncated) == (3, False, False)
        # There is no shell.
        assert (await pi.exec("echo", ["$HOME; ls"])).stdout == "$HOME; ls\n"
        assert (await pi.exec("pwd", cwd=str(tmp_path))).stdout == f"{tmp_path}\n"
        missing = await pi.exec("no-such-program")
        assert missing.code == 1
        assert "no-such-program" in missing.stderr
        with pytest.raises(TypeError):
            await pi.exec("ls", "-l")
        with pytest.raises(ValueError, match="more than 0"):
            await pi.exec("ls", timeout=0)


async def test_exec_stops_a_program_that_writes_without_end(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ppi._tools.MAX_CAPTURE", 1000)
    apis: list[ExtensionAPI] = []
    async with talk(apis.append):
        done = await apis[0].exec("yes")
    assert done.stdout == "y\n" * 500
    assert (done.killed, done.truncated) == (True, True)
    assert done.code


async def test_exec_ends_the_program_and_what_it_started(server: FakeServer) -> None:
    server.reply(*anthropic_tools(("wait", {})))
    apis: list[ExtensionAPI] = []

    def extension(pi: ExtensionAPI) -> None:
        apis.append(pi)

        @pi.register_tool
        async def wait(ctx: ToolContext) -> str:
            """Wait."""
            asyncio.get_running_loop().call_later(0.3, ctx.abort)
            done = await pi.exec(
                "sh",
                [
                    "-c",
                    "trap 'echo cleaned; exit 5' TERM; echo $$; while :; do sleep 0.05; done",
                ],
                signal=ctx.signal,
            )
            return f"{done.stdout.split()[-1]} {done.code} {done.killed}"

    async with talk(extension) as it:
        # One that ignores SIGTERM is killed a second later.
        began = time.monotonic()
        script = "trap '' TERM; echo $$; sleep 60 & wait; sleep 60"
        done = await apis[0].exec("sh", ["-c", script], timeout=0.2)
        assert 1.1 < time.monotonic() - began < 3
        assert (done.killed, done.code) == (True, 128 + signal.SIGKILL)
        with pytest.raises(ProcessLookupError):
            os.killpg(int(done.stdout), 0)
        await it.session.prompt("Go")
        assert it.said[2] == ("toolResult", "cleaned 5 True")


async def test_shutdown_waits_for_handlers_but_not_for_ever(
    server: FakeServer,
) -> None:
    seen: list[str] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_shutdown")
        async def clean(event: Any, ctx: ExtensionContext) -> None:
            assert not ctx.signal.cancelled
            await asyncio.sleep(0.05)
            pi.append_entry("bye")
            seen.append("clean")
            with pytest.raises(SessionClosedError):
                pi.send_user_message("More")

        @pi.on("session_shutdown")
        async def hang(event: Any, ctx: ExtensionContext) -> None:
            while True:
                try:
                    await asyncio.sleep(60)
                except asyncio.CancelledError:
                    seen.append("cancelled")
                    raise

    server.reply(*anthropic_reply("One"))
    async with talk(extension) as it:
        await it.session.prompt("Go")
        began = time.monotonic()
        # Both wait for the same end, and handlers hear of it once.
        await asyncio.gather(it.session.close(), it.session.close())
        assert 1.9 < time.monotonic() - began < 3
        await it.session.close()
    assert seen == ["clean", "cancelled"]
    assert not it.errors
    assert it.entries[-1]["customType"] == "bye"


async def test_session_start_that_is_cancelled_or_fails(server: FakeServer) -> None:
    waits = asyncio.Event()
    ended: list[str] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        async def wait(event: Any, ctx: ExtensionContext) -> None:
            waits.set()
            await asyncio.Event().wait()

        pi.on("session_shutdown")(lambda event, ctx: ended.append("ended"))

    task = asyncio.create_task(create_agent_session(extensions=[extension]))
    await waits.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ended == ["ended"]


BUSY = """
import asyncio
from pathlib import Path

def note(text):
    with open("log", "a") as file:
        file.write(text + "\\n")

def extension(pi):
    @pi.on("session_start")
    def start(event, ctx):
        note("start " + event["reason"])
        pi.append_entry("state", {"open": True})

    @pi.on("agent_settled")
    def settled(event, ctx):
        note(f"settled {event['aborted']}")

    @pi.on("session_shutdown")
    async def stop(event, ctx):
        await asyncio.sleep(0.05)
        pi.append_entry("state", {"open": False})
        note("stop " + event["reason"])
        HANG
"""


@pytest.mark.parametrize(
    ("number", "status"),
    [(signal.SIGINT, -signal.SIGINT), (signal.SIGTERM, 143), (None, 0)],
)
def test_ppi_tells_extensions_that_it_ends(
    server: FakeServer, tmp_path: Path, number: int | None, status: int
) -> None:
    write("one.py", BUSY.replace("HANG", ""))
    barrier = Barrier()
    server.reply(
        MESSAGE_START, *anthropic_text(0, "Hel", barrier, "lo"), *anthropic_reply()[-2:]
    )
    with started(PPI, "-p", "Hi", "-e", "one.py") as process:
        assert process.stdout
        assert os.read(process.stdout.fileno(), 100) == b"Hel"
        if number:
            process.send_signal(number)
        else:
            barrier.release()
        _, errors = process.communicate(timeout=10)
    barrier.release()
    assert (process.returncode, errors) == (status, b"")
    settled = f"settled {bool(number)}"
    assert Path("log").read_text("utf-8").split("\n") == [
        *("start startup", settled, "stop quit", "")
    ]
    (path,) = (tmp_path / "home").rglob("*.jsonl")
    written = entries(path)
    states = [entry["data"] for entry in written if entry["type"] == "custom"]
    assert states == [{"open": True}, {"open": False}]
    assert written[-2]["message"]["stopReason"] == ("aborted" if number else "stop")


def test_second_ctrl_c_ends_a_shutdown_that_hangs(server: FakeServer) -> None:
    write("one.py", BUSY.replace("HANG", "await asyncio.Event().wait()"))
    server.reply(*anthropic_reply("Hi"))
    with started(PPI, "-p", "Hi", "-e", "one.py") as process:
        assert process.stdout
        assert os.read(process.stdout.fileno(), 100) == b"Hi"
        time.sleep(0.5)
        began = time.monotonic()
        process.send_signal(signal.SIGINT)
        process.communicate(timeout=10)
        assert time.monotonic() - began < 1
    assert process.returncode == -signal.SIGINT


def test_ppi_ends_well_if_an_extension_took_care_of_the_prompt(
    server: FakeServer, tmp_path: Path
) -> None:
    write(
        "one.py",
        "def extension(pi):\n"
        "    @pi.on('input')\n"
        "    def take(event, ctx):\n"
        "        return {'action': 'handled'}\n",
    )
    done = run("-p", "Hi", "-e", "one.py")
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")
    assert not list((tmp_path / "home").rglob("*.jsonl"))
    assert not server.requests


async def test_entries_and_messages_survive_continuing_forking_and_pi(
    server: FakeServer, tmp_path: Path, pi: tuple[Path, Path]
) -> None:
    server.reply(*anthropic_reply("One"))
    apis: list[ExtensionAPI] = []
    async with talk(apis.append) as it:
        await it.session.prompt("Go")
        apis[0].send_message(message("Remember", details={"n": 1}))
        apis[0].append_entry("state", {"n": 2})
        path = it.session.session_file
    assert path
    before = path.read_bytes()
    copies = [path, fork_session(path)]
    seen: list[ContextEvent] = []

    def redact(pi: ExtensionAPI) -> None:
        pi.on("context")(lambda event, ctx: seen.append(event))

        @pi.on("message_end")
        def end(event: MessageEnd, ctx: ExtensionContext) -> MessageReplacement:
            text = json.dumps(event["message"]).replace("Two", "2")
            return {"message": json.loads(text)}

    for copy in copies:
        server.reply(*anthropic_reply("Two"))
        async with talk(redact, file=copy) as it:
            (custom,) = [m for m in it.session.messages if m["role"] == "custom"]
            assert custom["customType"] == "note"
            assert custom.get("details") == {"n": 1}
            await it.session.prompt("On")
        assert not it.errors
        assert asked(server, -1) == ["Go", "Remember", "On"]
        assert custom in seen[-1]["messages"]
        assert it.said[-1] == ("assistant", "2")
        kinds = [e["customType"] for e in entries(copy) if "customType" in e]
        assert kinds == ["note", "state"]
    assert path.read_bytes().startswith(before)

    server.reply(*anthropic_reply("Welcome"))
    theirs = tmp_path / "copy.jsonl"
    theirs.write_bytes(path.read_bytes())
    args = (*pi, tmp_path / "project", server, "--session", str(theirs), "-p", "Pi")
    assert await asyncio.to_thread(run_pi, *args) == "Welcome\n"
    texts = [text for text in asked(server, -1) if text != "Pi"]
    assert texts == ["Go", "Remember", "On"]


async def test_each_attempt_is_a_run_of_its_own_for_extensions(
    server: FakeServer,
) -> None:
    server.reply("Busy", status=503)
    server.reply(*anthropic_reply("Fine"))
    seen: list[Any] = []

    def extension(pi: ExtensionAPI) -> None:
        for name in EVENTS:
            pi.on(cast(Any, name))(lambda event, ctx: seen.append(event))

        @pi.on("before_agent_start")
        def force(event: Any, ctx: ExtensionContext) -> BeforeAgentStartResult:
            return {"systemPrompt": "Forced"}

    async with talk(extension) as it:
        await it.session.prompt("Go")
    names = [
        event["type"] for event in seen if not event["type"].startswith("message_")
    ]
    request = ["context", "before_provider_request"]
    assert names == [
        *("session_start", "input", "before_agent_start"),
        *("agent_start", "turn_start", *request, "turn_end", "agent_end"),
        *("agent_start", "turn_start", *request, "turn_end", "agent_end"),
        *("agent_settled", "session_shutdown"),
    ]
    # As in pi, only subscribers hear that it goes on.
    ends = [event for event in seen if event["type"] == "agent_end"]
    assert [set(event) for event in ends] == [{"type", "messages"}] * 2
    turns = [event["turnIndex"] for event in seen if event["type"] == "turn_start"]
    assert turns == [0, 0]
    assert [e["willRetry"] for e in it.events if e["type"] == "agent_end"] == [
        *(True, False)
    ]
    assert server.requests[0] == server.requests[1]
    assert server.requests[1].body["system"] == "Forced"


async def test_messages_around_a_retry_are_neither_lost_nor_misplaced(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ppi._session.RETRY_SECONDS", 0.1)
    server.reply("Busy", status=503)
    for text in ("One", "Two", "Three", "Four"):
        server.reply(*anthropic_reply(text))

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("turn_end")
        def turn(event: Any, ctx: ExtensionContext) -> None:
            if len(server.requests) == 1:
                pi.send_message(message("turn"), trigger_turn=False)

        @pi.on("agent_end")
        def agent(event: Any, ctx: ExtensionContext) -> None:
            if len(server.requests) == 1:
                pi.send_message(message("end"), trigger_turn=False)
                pi.send_user_message("follow", deliver_as="followUp")
                pi.send_message(message("trigger"), trigger_turn=True)
                pi.send_user_message("steer", deliver_as="steer")

    async with talk(extension) as it:

        def listener(event: AgentEvent) -> None:
            if event["type"] == "auto_retry_start":
                waits.set()

        waits = asyncio.Event()
        it.session.subscribe(listener)
        prompt = asyncio.create_task(it.session.prompt("Go"))
        await waits.wait()
        await it.session.steer("waiting")
        await prompt
    assert not it.errors
    kinds = [entry["type"] for entry in it.entries]
    edit = it.entries[kinds.index("context_edit")]
    failed = it.entries[kinds.index("context_edit") - 1]
    assert (edit["targetId"], failed["message"]["stopReason"]) == (
        failed["id"],
        "error",
    )
    assert it.said == [
        *(("user", "Go"), ("assistant", ""), ("custom_message", "turn")),
        *(("custom_message", "trigger"), ("assistant", "One")),
        *(("custom_message", "end"), ("user", "steer"), ("assistant", "Two")),
        *(("user", "waiting"), ("assistant", "Three")),
        *(("user", "follow"), ("assistant", "Four")),
    ]
    assert asked(server, 1) == ["Go", "turn", "trigger"]


@pytest.mark.parametrize("stop_reason", ["error", "stop", "toolUse"])
async def test_replaced_failure_is_still_retried(
    server: FakeServer, stop_reason: str
) -> None:
    server.reply("Busy", status=503)
    server.reply(*anthropic_reply("Fine"))
    call = {"type": "toolCall", "id": "x", "name": "bash"}
    content = [{**call, "arguments": {"command": "touch ran"}}]

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("message_end")
        def end(event: MessageEnd, ctx: ExtensionContext) -> Any:
            if cast(Any, event["message"]).get("stopReason") == "error":
                changes = {"stopReason": stop_reason, "errorMessage": "Hidden"}
                return {"message": {**event["message"], **changes, "content": content}}
            return None

    async with talk(extension) as it:
        await it.session.prompt("Go")
        assert [m["role"] for m in it.session.messages] == [
            *("system", "user", "assistant")
        ]
    assert not it.errors
    assert not ran()
    failed, edit = it.entries[-3:-1]
    assert failed["message"]["errorMessage"] == "Hidden"
    assert (edit["type"], edit["targetId"]) == ("context_edit", failed["id"])
    (start,) = [e for e in it.events if e["type"] == "auto_retry_start"]
    assert start["errorMessage"] == "Hidden"
    assert server.requests[0] == server.requests[1]


@pytest.mark.parametrize("name", ["message_end", "turn_end", "agent_end", "wait"])
async def test_abort_prevents_or_ends_a_retry(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setattr("ppi._session.RETRY_SECONDS", 60)
    server.reply("Busy", status=503)
    server.reply(*anthropic_reply("Later"))

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("turn_start")
        async def later(event: Any, ctx: ExtensionContext) -> None:
            if name == "wait" and not server.requests:
                pi.events.emit("stop", ctx.abort)

        @pi.events.on("stop")
        async def stop(abort: Callable[[], None]) -> None:
            await waits.wait()
            pi.send_user_message("queued", deliver_as="steer")
            abort()

        if name != "wait":

            @pi.on(cast(Any, name))
            def end(event: Any, ctx: ExtensionContext) -> None:
                last = event.get("message", {})
                if name == "agent_end" or last.get("stopReason") == "error":
                    ctx.abort()

    waits = asyncio.Event()
    async with talk(extension) as it:

        def listener(event: AgentEvent) -> None:
            if event["type"] == "auto_retry_start":
                waits.set()

        it.session.subscribe(listener)
        async with asyncio.timeout(2):
            await it.session.prompt("Go")
        assert it.events[-1] == {"type": "agent_settled", "aborted": True}
        ends = [event for event in it.events if event["type"] == "agent_end"]
        outline = [
            e.get("message", {}).get("stopReason", e["type"]) for e in it.entries
        ]
        if name == "wait":
            assert outline[-3:] == ["error", "context_edit", "aborted"]
            assert [event["willRetry"] for event in ends] == [True, False]
            # An abort keeps the queue.
            assert it.session.get_steering_messages() == ["queued"]
        else:
            assert outline[-1] == "error"
            assert [event["willRetry"] for event in ends] == [False]
            assert not waits.is_set()
    assert not it.errors
    assert len(server.requests) == 1


async def test_queued_message_that_cannot_be_saved_is_queued_again(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.reply(*anthropic_tools(("bash", {"command": "true"})))
    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))
    seen: list[str] = []
    is_full = False
    write = os.write

    def failing(descriptor: int, data: Any) -> int:
        if is_full and b"steer!" in bytes(data):
            raise OSError(28, "No space left on device")
        return write(descriptor, data)

    monkeypatch.setattr("ppi._session_file.os.write", failing)

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("input")
        def change(event: InputEvent, ctx: ExtensionContext) -> InputDecision:
            seen.append(event["text"])
            return {"action": "transform", "text": event["text"] + "!"}

    async with talk(extension) as it:

        def listener(event: AgentEvent) -> None:
            if event["type"] == "tool_execution_start":
                queue.append(asyncio.ensure_future(it.session.steer("steer")))
                queue.append(asyncio.ensure_future(it.session.follow_up("follow")))

        queue: list[Any] = []
        unsubscribe = it.session.subscribe(listener)
        is_full = True
        with pytest.raises(SessionFileError, match="No space left"):
            await it.session.prompt("Go")
        unsubscribe()
        assert it.session.get_steering_messages() == ["steer!"]
        assert it.session.get_follow_up_messages() == ["follow"]
        update = [e for e in it.events if e["type"] == "queue_update"][-1]
        assert update["steering"] == ["steer!"]
        assert ("user", "steer!") not in it.said
        is_full = False
        await it.session.prompt("Again")
        assert not it.session.get_steering_messages()
    said = [text for role, text in it.said if role == "user"]
    assert said == ["Go!", "Again!", "steer!", "follow!"]
    # The handlers saw it once.
    assert seen == ["Go", "steer", "Again", "follow"]


async def test_message_for_the_next_prompt_waits_until_it_is_saved(
    server: FakeServer,
) -> None:
    server.reply(*anthropic_reply("One"))
    apis: list[ExtensionAPI] = []
    async with talk(apis.append) as it:
        apis[0].send_message(message("next"), deliver_as="nextTurn")

        def listener(event: AgentEvent) -> None:
            if event["type"] == "agent_start":
                raise ZeroDivisionError

        unsubscribe = it.session.subscribe(listener)
        with pytest.raises(ZeroDivisionError):
            await it.session.prompt("Go")
        unsubscribe()
        await it.session.prompt("Go")
    assert asked(server, 0) == ["Go", "next"]
