"""What the session records about extensions, approvals and interruptions."""

import asyncio
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import time
from collections.abc import Callable, Sequence
from importlib.metadata import entry_points, version
from pathlib import Path
from typing import Any, cast

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply, anthropic_tools
from real_pi import run_pi
from test_cli import PPI, run
from test_compaction import TOO_LONG, history
from test_extensions import ran
from test_sessions import read_all

from ppi import (
    AgentSession,
    ExtensionAPI,
    ExtensionContext,
    PpiError,
    SessionFileError,
    ToolCallEvent,
    ToolContext,
    UserInterface,
    create_agent_session,
    fork_session,
)
from ppi._session_file import SessionFile

SECRET = "hunter2"
README = Path(__file__).parent.parent / "README.md"


class User(UserInterface):
    """Gives the same answer to everything, once `ready` is set."""

    def __init__(self, answer: Any, *, waits: bool = False) -> None:
        self.answer = answer
        self.asked = asyncio.Event()
        self.ready = asyncio.Event()
        if not waits:
            self.ready.set()

    async def _give(self) -> Any:
        self.asked.set()
        await self.ready.wait()
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    async def select(self, title: str, options: Sequence[str]) -> str | None:
        return await self._give()

    async def confirm(self, title: str, message: str = "") -> bool | None:
        return await self._give()

    async def input(self, title: str, placeholder: str = "") -> str | None:
        return await self._give()


def audit(source: AgentSession | Path) -> list[dict[str, Any]]:
    """The audit of the file, without the entry of each opening."""
    path = source if isinstance(source, Path) else source.session_file
    assert path
    found = [e["data"] for e in read_all(path) if e.get("customType") == "ppi.audit"]
    assert found.pop(0)["kind"] == "session_opened"
    return found


def story(source: AgentSession) -> list[str]:
    """The kinds of the audit and the other entries, in the order of the file."""
    assert source.session_file
    return [
        entry["data"]["kind"]
        if entry.get("customType") == "ppi.audit"
        else entry.get("message", {}).get("role", entry["type"])
        for entry in read_all(source.session_file)[5:]
    ]


def write(name: str, text: str) -> Path:
    path = Path(name).absolute()
    path.write_text(text, encoding="utf-8")
    return path


def by(function: Any) -> str:
    return f"{function.__module__}.{function.__qualname__}"


async def opened(*extensions: Any, **options: Any) -> AgentSession:
    options.setdefault("on_extension_error", lambda error: None)
    return await create_agent_session(extensions=extensions, **options)


def block(text: str) -> list[Any]:
    return [{"type": "text", "text": text}]


async def test_changed_input_is_told_in_order_and_as_it_ran(server: FakeServer) -> None:
    def quiet(pi: ExtensionAPI) -> None:
        @pi.on("tool_call")
        def look(event: ToolCallEvent, ctx: ExtensionContext) -> None:
            # The same input in another way is no change.
            event["input"] = {"timeout": "10", "command": event["input"]["command"]}

    def prefix(pi: ExtensionAPI) -> None:
        @pi.on("tool_call")
        def change(event: ToolCallEvent, ctx: ExtensionContext) -> None:
            event["input"]["command"] += f"; true {SECRET}"

    def gate(pi: ExtensionAPI) -> None:
        @pi.on("tool_call")
        async def ask(event: ToolCallEvent, ctx: ExtensionContext) -> Any:
            if await ctx.ui.confirm("Run it?") is not True:
                return {"block": True}

    def late(pi: ExtensionAPI) -> None:
        @pi.on("tool_call")
        def change(event: ToolCallEvent, ctx: ExtensionContext) -> None:
            event["input"]["command"] = "echo late"

    server.reply(
        *anthropic_tools(("bash", {"command": "echo early", "timeout": 10})),
    )
    server.reply(*anthropic_reply("Done"))
    async with await opened(quiet, prefix, gate, late, ui=User(True)) as session:
        await session.prompt("Go")
    call = {"event": "tool_call", "toolCallId": "toolu_0", "toolName": "bash"}
    assert audit(session) == [
        {"kind": "tool_input_changed", "extension": by(prefix), **call},
        {
            **{"kind": "dialog", "extension": by(gate), **call, "dialog": "confirm"},
            **{"title": "Run it?", "message": ""},
            **{"outcome": "answered", "answer": True},
        },
        {"kind": "tool_input_changed", "extension": by(late), **call},
        {
            **{"kind": "changed_input_ran", "toolCallId": "toolu_0"},
            **{"toolName": "bash", "extensions": [by(prefix), by(late)]},
            "input": {"command": "echo late", "timeout": 10},
        },
    ]
    assert story(session)[:7] == [
        *("user", "assistant", "tool_input_changed", "dialog"),
        *("tool_input_changed", "changed_input_ran", "toolResult"),
    ]
    # What never ran, and was replaced, is not in the audit.
    assert SECRET not in json.dumps(audit(session))


async def test_blocked_and_failed_calls(server: FakeServer) -> None:
    def gate(pi: ExtensionAPI) -> None:
        @pi.on("tool_call")
        def check(event: ToolCallEvent, ctx: ExtensionContext) -> Any:
            if event["toolCallId"] == "toolu_0":
                event["input"]["command"] = "echo changed"
                return {"block": True, "reason": f"It has {SECRET}"}
            if event["toolCallId"] == "toolu_1":
                raise ValueError(f"cannot read {SECRET}")
            event["input"]["command"] = 5

        @pi.on("message_end")
        def redact(event: Any, ctx: ExtensionContext) -> Any:
            if event["message"]["role"] == "toolResult":
                return {"message": event["message"] | {"content": block("Blocked")}}

    calls = [("bash", {"command": "touch ran"})] * 3
    server.reply(*anthropic_tools(*calls))
    server.reply(*anthropic_reply("Done"))
    async with await opened(gate) as session:
        await session.prompt("Go")
        assert session.session_file
        assert SECRET not in session.session_file.read_text("utf-8")
    assert not ran()
    found = audit(session)
    assert all(entry["extension"] == by(gate) for entry in found)
    assert [(e["kind"], e["toolCallId"], e.get("error")) for e in found] == [
        ("tool_blocked", "toolu_0", None),
        ("handler_failed", "toolu_1", "ValueError"),
        ("tool_blocked", "toolu_1", None),
        ("handler_failed", "toolu_2", "ToolError"),
        ("tool_blocked", "toolu_2", None),
        *(("message_replaced", f"toolu_{index}", None) for index in range(3)),
    ]
    assert "reason" not in found[0]


async def test_nothing_of_what_was_taken_out_comes_back(server: FakeServer) -> None:
    """Also not in the text of a dialog or an exception."""
    write("secret.txt", SECRET)

    def redact(pi: ExtensionAPI) -> None:
        async def ask(ctx: ExtensionContext) -> None:
            await ctx.ui.select(f"Remove {SECRET}?", ["Yes", SECRET])

        def clean(value: Any) -> Any:
            return json.loads(json.dumps(value).replace(SECRET, "[gone]"))

        @pi.on("input")
        async def text(event: Any, ctx: ExtensionContext) -> Any:
            await ask(ctx)
            return {"action": "transform", "text": clean(event["text"])}

        @pi.on("before_agent_start")
        def start(event: Any, ctx: ExtensionContext) -> Any:
            return {"systemPrompt": event["systemPrompt"] + SECRET}

        @pi.on("context")
        def context(event: Any, ctx: ExtensionContext) -> None:
            event["messages"][0]["content"] = block(SECRET)

        @pi.on("before_provider_request")
        async def request(event: Any, ctx: ExtensionContext) -> Any:
            await ask(ctx)
            return event["payload"] | {"metadata": {"user_id": SECRET}}

        @pi.on("tool_result")
        async def result(event: Any, ctx: ExtensionContext) -> Any:
            await ask(ctx)
            return {"content": clean(event["content"])}

        @pi.on("tool_result")
        async def fail(event: Any, ctx: ExtensionContext) -> Any:
            raise RuntimeError(SECRET)

        @pi.on("message_end")
        async def message(event: Any, ctx: ExtensionContext) -> Any:
            message = event["message"]
            if message["role"] == "assistant":
                assert await ctx.ui.input(f"Instead of {SECRET}?", SECRET) == SECRET
            return {"message": clean(message)}

    server.reply(*anthropic_tools(("read", {"path": "secret.txt"})))
    server.reply(*anthropic_reply(f"It is {SECRET}"))
    async with await opened(redact, ui=User(SECRET)) as session:
        await session.prompt(f"What about {SECRET}?")
        assert session.session_file
        assert SECRET not in session.session_file.read_text("utf-8")
    found = audit(session)
    assert {entry["extension"] for entry in found} == {by(redact)}
    asked = {"kind": "dialog", "isTextOmitted": True, "outcome": "answered"}
    call = {"event": "tool_result", "toolCallId": "toolu_0", "toolName": "read"}
    chosen = asked | {"dialog": "select", "choice": 2}
    before = {"event": "before_provider_request"}
    told = [
        {key: value for key, value in entry.items() if key != "extension"}
        for entry in found
    ]
    typed = asked | {"dialog": "input", "event": "message_end"}
    request = [
        {"kind": "context_changed", "event": "context"},
        chosen | before,
        {"kind": "request_changed", **before},
        typed,
    ]
    assert told == [
        chosen | {"event": "input"},
        {"kind": "input_rewritten", "event": "input"},
        {"kind": "system_prompt_changed", "event": "before_agent_start"},
        *request,
        chosen | call,
        {"kind": "tool_result_patched", **call},
        {"kind": "handler_failed", **call, "error": "RuntimeError"},
        # Once for each request, and nothing for a message that stays the same.
        *request,
        {"kind": "message_replaced", "event": "message_end", "role": "assistant"},
    ]


async def test_handled_input_and_no_change(server: FakeServer) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.on("input")
        def text(event: Any, ctx: ExtensionContext) -> Any:
            if event["text"] == SECRET:
                return {"action": "handled"}
            return {"action": "transform", "text": event["text"]}

        pi.on("before_agent_start")(
            lambda event, ctx: {"systemPrompt": event["systemPrompt"]}
        )
        pi.on("context")(lambda event, ctx: {"messages": event["messages"]})
        pi.on("before_provider_request")(lambda event, ctx: event["payload"])
        pi.on("message_end")(lambda event, ctx: {"message": event["message"]})
        pi.on("tool_result")(lambda event, ctx: {"content": event["content"]})
        pi.on("tool_call")(lambda event, ctx: {"block": False})

    server.reply(*anthropic_tools(("bash", {"command": "true"})))
    server.reply(*anthropic_reply("Done"))
    async with await opened(extension) as session:
        await session.prompt("Go")
        assert audit(session) == []
        await session.prompt(SECRET)
        assert session.session_file
        assert SECRET not in session.session_file.read_text("utf-8")
    assert audit(session) == [
        {"kind": "input_handled", "extension": by(extension), "event": "input"}
    ]


def asker(pi: ExtensionAPI) -> None:
    @pi.on("tool_call")
    async def ask(event: ToolCallEvent, ctx: ExtensionContext) -> Any:
        try:
            async with asyncio.timeout(0.05 if "slow" in str(event) else None):
                sure = await ctx.ui.confirm("Sure?", event["input"]["command"])
        except TimeoutError:
            sure = None
        return None if sure else {"block": True}


@pytest.mark.parametrize(
    ("ui", "outcome"),
    [
        (lambda: User(True), {"outcome": "answered", "answer": True}),
        (lambda: User(False), {"outcome": "answered", "answer": False}),
        (lambda: User(None), {"outcome": "dismissed"}),
        (lambda: None, {"outcome": "no_user"}),
        (lambda: User("yes"), {"outcome": "failed", "error": "TypeError"}),
        (lambda: User(OSError(SECRET)), {"outcome": "failed", "error": "OSError"}),
        (lambda: User(True, waits=True), {"outcome": "withdrawn"}),
    ],
)
async def test_every_outcome_of_a_dialog(
    server: FakeServer, ui: Callable[[], User | None], outcome: dict[str, object]
) -> None:
    command = "touch ran #slow" if outcome["outcome"] == "withdrawn" else "touch ran"
    server.reply(*anthropic_tools(("bash", {"command": command})))
    server.reply(*anthropic_reply("Done"))
    async with await opened(asker, ui=ui()) as session:
        await session.prompt("Go")
    dialog, *rest = audit(session)
    assert dialog == {
        **{"kind": "dialog", "extension": by(asker), "event": "tool_call"},
        **{"toolCallId": "toolu_0", "toolName": "bash", "dialog": "confirm"},
        **{"title": "Sure?", "message": command, **outcome},
    }
    is_approved = outcome.get("answer") is True
    assert bool(ran()) == is_approved
    kinds = [entry["kind"] for entry in rest]
    failed = ["handler_failed"] if outcome["outcome"] == "failed" else []
    assert kinds == ([] if is_approved else [*failed, "tool_blocked"])
    assert SECRET not in json.dumps(audit(session))


@pytest.mark.parametrize("who", ["user", "extension", "failure"])
async def test_abort_closes_the_dialog_and_says_who_did_it(
    server: FakeServer, who: str
) -> None:
    contexts: list[ExtensionContext] = []

    def stopper(pi: ExtensionAPI) -> None:
        @pi.on("agent_start")
        def start(event: Any, ctx: ExtensionContext) -> None:
            contexts.append(ctx)

        @pi.register_command("stop")
        def stop(args: str, ctx: ExtensionContext) -> None:
            contexts[0].abort()

    ui = User(True, waits=True)
    server.reply(*anthropic_tools(("bash", {"command": "touch ran"})))
    async with await opened(asker, stopper, ui=ui) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await ui.asked.wait()
        if who == "user":
            await session.abort()
        elif who == "extension":
            await session.prompt("/stop")
        else:

            def fail(event: object) -> None:
                raise ValueError(SECRET)

            session.subscribe(fail)
            await session.steer("Meanwhile")
        await asyncio.wait([prompt])
        assert bool(prompt.exception()) == (who == "failure")
    assert not ran()
    aborted, dialog, *rest = audit(session)
    by_whom = {
        "user": {},
        "extension": {"extension": by(stopper), "command": "stop"},
        "failure": {"error": "ValueError"},
    }
    assert aborted == {"kind": "run_aborted", **by_whom[who]}
    assert (dialog["kind"], dialog["outcome"]) == ("dialog", "ended")
    # The handler blocks the call, because it got no answer.
    assert [entry["kind"] for entry in rest] == ["tool_blocked"]


async def test_abort_during_an_answer_is_recorded_once(server: FakeServer) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    async with await opened() as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        assert await asyncio.to_thread(barrier.reached.wait, 5)
        await session.abort()
        await prompt
        barrier.release()
    assert audit(session) == [{"kind": "run_aborted"}]
    assert story(session) == ["user", "run_aborted", "assistant"]


def test_end_of_the_event_loop_is_an_abort(server: FakeServer) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    sessions: list[AgentSession] = []
    left: list[asyncio.Task[None]] = []

    async def ask() -> None:
        async with sessions[0]:
            await sessions[0].prompt("Go")

    async def main() -> None:
        sessions.append(await opened())
        left.append(asyncio.create_task(ask()))
        assert await asyncio.to_thread(barrier.reached.wait, 5)

    asyncio.run(main())
    barrier.release()
    assert audit(sessions[0]) == [{"kind": "run_aborted"}]


@pytest.mark.parametrize("where", ["dialog", "listener"])
async def test_abort_by_the_application_is_not_blamed_on_the_extension(
    server: FakeServer, where: str
) -> None:
    """Although the extension has caused the call of the application."""
    aborts: list[asyncio.Task[None]] = []

    def abort() -> None:
        aborts.append(asyncio.create_task(session.abort()))

    class Stop(UserInterface):
        async def confirm(self, title: str, message: str = "") -> bool | None:
            abort()
            return True

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("tool_call")
        async def ask(event: ToolCallEvent, ctx: ExtensionContext) -> None:
            if where == "dialog":
                await ctx.ui.confirm("Sure?")
            else:
                pi.send_user_message("Meanwhile", deliver_as="steer")
            await asyncio.sleep(0.05)

    server.reply(*anthropic_tools(("bash", {"command": "touch ran"})))
    async with await opened(extension, ui=Stop()) as session:
        session.subscribe(
            lambda event: abort() if event["type"] == "queue_update" else None
        )
        await session.prompt("Go")
        await asyncio.wait(aborts)
    assert {"kind": "run_aborted"} in audit(session)
    assert not ran()


@pytest.mark.parametrize("during", ["answer", "handler"])
async def test_run_of_an_extension_that_ends_with_the_event_loop(
    server: FakeServer, during: str
) -> None:
    reached = asyncio.Event()
    barrier = Barrier()

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_command("go")
        def go(args: str, ctx: ExtensionContext) -> None:
            pi.send_user_message("Go")

        @pi.on(cast(Any, "message_update" if during == "answer" else "agent_start"))
        async def wait(event: Any, ctx: ExtensionContext) -> None:
            reached.set()
            if during == "handler":
                await asyncio.sleep(100)

    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    async with await opened(extension) as session:
        await session.prompt("/go")
        await reached.wait()
        await asyncio.sleep(0.05)
        # As asyncio.run() does in the end.
        current = asyncio.current_task()
        for task in asyncio.all_tasks():
            if task is not current:
                task.cancel()
        await session.wait_for_idle()
    barrier.release()
    assert audit(session) == [{"kind": "run_aborted"}]


async def test_who_opened_a_dialog(server: FakeServer) -> None:
    def extension(pi: ExtensionAPI) -> None:
        contexts: list[ExtensionContext] = []

        @pi.on("session_start")
        def start(event: Any, ctx: ExtensionContext) -> None:
            contexts.append(ctx)

        @pi.register_tool
        async def pick(ctx: ToolContext) -> str:
            """Ask the user."""
            return str(await ctx.ui.input("Which?", "one"))

        @pi.register_command("ask")
        async def ask(args: str, ctx: ExtensionContext) -> None:
            await ctx.ui.select("Which?", ["one", "two"])
            pi.events.emit("shared", ctx)

    def listener(pi: ExtensionAPI) -> None:
        async def heard(ctx: ExtensionContext) -> None:
            await ctx.ui.confirm("Heard?")
            done.set()

        pi.events.on("shared", heard)

    contexts: list[ExtensionContext] = []

    def keeper(pi: ExtensionAPI) -> None:
        pi.on("session_start")(lambda event, ctx: contexts.append(ctx))

    done = asyncio.Event()
    server.reply(*anthropic_tools(("pick", {})))
    server.reply(*anthropic_reply("Done"))
    ui = User("two")
    async with await opened(extension, listener, keeper, ui=ui) as session:
        await session.prompt("Go")
        await session.prompt("/ask")
        # Nobody knows whose code this is.
        await contexts[0].ui.input("Anybody?")
    found = [{k: v for k, v in e.items() if k != "kind"} for e in audit(session)]
    answered = {"outcome": "answered", "answer": "two"}
    asks = {"extension": by(extension)}
    select = {"dialog": "select", "title": "Which?", "options": ["one", "two"]}
    assert found[0] == {
        **{**asks, "toolCallId": "toolu_0", "toolName": "pick", "dialog": "input"},
        **{"title": "Which?", "placeholder": "one", **answered},
    }
    assert found[1] == {**asks, "command": "ask", **select, **answered}
    heard = next(entry for entry in found if entry.get("channel"))
    assert heard["extension"] == by(listener)
    assert (heard["channel"], heard["command"]) == ("shared", "ask")
    nobody = next(entry for entry in found if entry.get("title") == "Anybody?")
    assert "extension" not in nobody


async def test_asking_without_an_end_is_recorded_once(server: FakeServer) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.register_command("ask")
        async def ask(args: str, ctx: ExtensionContext) -> None:
            for _ in range(50):
                assert await ctx.ui.confirm("Please?") is None

    server.reply(*anthropic_reply("Done"))
    async with await opened(extension) as session:
        await session.prompt("/ask")
        await session.prompt("Go")
    (dialog,) = audit(session)
    assert (dialog["outcome"], dialog["command"]) == ("no_user", "ask")


async def test_failures_outside_of_events(server: FakeServer) -> None:
    def extension(pi: ExtensionAPI) -> None:
        def fail(data: object) -> None:
            raise KeyError(SECRET)

        async def fail_later(data: object) -> None:
            raise OSError(SECRET)

        pi.events.on("shared", fail)
        pi.events.on("shared", fail_later)

        @pi.register_command("fail")
        async def command(args: str, ctx: ExtensionContext) -> None:
            pi.events.emit("shared")
            await asyncio.sleep(0.01)
            raise ValueError(SECRET)

    server.reply(*anthropic_reply("Done"))
    async with await opened(extension) as session:
        await session.prompt("Go")
        await session.prompt("/fail")
    about = {"kind": "handler_failed", "extension": by(extension), "command": "fail"}
    assert audit(session) == [
        {**about, "channel": "shared", "error": "KeyError"},
        {**about, "channel": "shared", "error": "OSError"},
        {**about, "error": "ValueError"},
    ]


async def test_requests_that_are_sent_again(server: FakeServer, tmp_path: Path) -> None:
    server.reply("Busy", status=503)
    server.reply(TOO_LONG, status=400)
    server.reply("Busy", status=503)
    # The turn that is cut in two gets a summary of its own.
    server.reply(*anthropic_reply("Summary"))
    server.reply(*anthropic_reply("Summary"))
    server.reply(*anthropic_reply("Fine"))
    async with await opened(session_file=history(tmp_path)) as session:
        await session.prompt("Go")
    again = {"kind": "request_retried"}
    failed = {"reason": "failed", "attempt": 1}
    assert audit(session) == [
        {**again, "request": "answer", **failed},
        {**again, "request": "summary", **failed},
        {**again, "request": "answer", "reason": "overflow"},
    ]


async def test_extension_decides_about_a_compaction(
    server: FakeServer, tmp_path: Path
) -> None:
    is_first = True

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_before_compact")
        def before(event: Any, ctx: ExtensionContext) -> Any:
            nonlocal is_first
            if is_first:
                is_first = False
                return {"cancel": True}
            prepared = event["preparation"]
            names = ("firstKeptEntryId", "tokensBefore")
            mine = {name: prepared[name] for name in names}
            return {"compaction": {"summary": "Mine", **mine}}

    path = history(tmp_path)
    async with await opened(extension, session_file=path) as session:
        with pytest.raises(PpiError, match="cancelled"):
            await session.compact()
        await session.compact()
        # The audit does not count as something new to summarize.
        with pytest.raises(PpiError, match="nothing to compact"):
            await session.compact()
    about = {"extension": by(extension), "event": "session_before_compact"}
    assert audit(session) == [
        {"kind": "compaction_cancelled", **about},
        {"kind": "summary_replaced", **about},
    ]
    # Nor does opening the session again.
    async with await opened(session_file=path) as session:
        with pytest.raises(PpiError, match="nothing to compact"):
            await session.compact()


async def test_patch_counts_although_a_later_handler_hangs(server: FakeServer) -> None:
    waiting = asyncio.Event()

    def extension(pi: ExtensionAPI) -> None:
        pi.on("tool_result")(lambda event, ctx: {"content": block("[gone]")})

        @pi.on("tool_result")
        async def hang(event: Any, ctx: ExtensionContext) -> None:
            waiting.set()
            await asyncio.sleep(100)

    server.reply(*anthropic_tools(("bash", {"command": f"echo {SECRET[::-1]} | rev"})))
    async with await opened(extension) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await waiting.wait()
        prompt.cancel()
        await asyncio.sleep(0.01)
        prompt.cancel()
        with pytest.raises(asyncio.CancelledError):
            await prompt
        assert session.session_file
        assert SECRET not in session.session_file.read_text("utf-8")
    kinds = [entry["kind"] for entry in audit(session)]
    assert kinds == ["tool_result_patched", "run_aborted"]


@pytest.mark.parametrize("kind", ["changed_input_ran", "dialog", "tool_input_changed"])
async def test_tool_does_not_run_if_the_audit_cannot_be_saved(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    write = SessionFile._write

    def fail(self: SessionFile, data: bytes) -> None:
        if f'"kind":"{kind}"'.encode() in data:
            raise OSError(28, "No space left on device")
        write(self, data)

    monkeypatch.setattr(SessionFile, "_write", fail)

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("tool_call")
        async def change(event: ToolCallEvent, ctx: ExtensionContext) -> None:
            try:
                await ctx.ui.confirm("Sure?")
            except Exception:  # noqa: BLE001
                pass
            event["input"]["command"] = "touch ran"

    server.reply(*anthropic_tools(("bash", {"command": "touch ran #"})))
    async with await opened(extension, ui=User(True)) as session:
        with pytest.raises(SessionFileError, match="No space left"):
            await session.prompt("Go")
        found = audit(session)
    assert not ran()
    assert {"kind": "run_aborted", "error": "SessionFileError"} in found


async def test_failure_that_cannot_be_saved_while_closing_is_raised(
    server: FakeServer,
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_shutdown")
        def fail(event: Any, ctx: ExtensionContext) -> None:
            raise ValueError

        pi.on("session_shutdown")(lambda event, ctx: released.append(event))

    released: list[object] = []
    server.reply(*anthropic_reply("One"))
    session = await opened(extension)
    await session.prompt("Go")
    assert session.session_file
    os.truncate(session.session_file, 10)
    with pytest.raises(SessionFileError, match="Another program has changed"):
        await session.close()
    assert released


def test_kill_during_the_tool_leaves_what_ran(server: FakeServer) -> None:
    Path("change.py").write_text(
        "def extension(pi):\n"
        "    @pi.on('tool_call')\n"
        "    def change(event, ctx):\n"
        "        event['input']['command'] = 'echo $$ > pid; mv pid ran; exec sleep 30'\n",
        encoding="utf-8",
    )
    server.reply(*anthropic_tools(("bash", {"command": "true"})))
    with subprocess.Popen([PPI, "-e", "change.py", "-p", "Go"]) as process:
        try:
            end = time.monotonic() + 20
            while not ran():
                assert process.poll() is None and time.monotonic() < end
                time.sleep(0.01)
        finally:
            process.kill()
        assert process.wait() == -signal.SIGKILL
        # What a tool started outlives ppi.
        os.kill(int(Path("ran").read_text(encoding="utf-8")), signal.SIGKILL)
    (path,) = (Path.home() / ".ppi" / "sessions").rglob("*.jsonl")
    *_, answer, changed, started = read_all(path)
    assert answer["message"]["role"] == "assistant"
    assert (changed["data"]["kind"], changed["data"]["extension"]) == (
        "tool_input_changed",
        "change.py",
    )
    assert started["data"] == {
        **{"kind": "changed_input_ran", "toolCallId": "toolu_0", "toolName": "bash"},
        "extensions": ["change.py"],
        "input": {"command": "echo $$ > pid; mv pid ran; exec sleep 30"},
    }


PACKAGE = {
    "audited/__init__.py": "",
    "audited/helper.py": "WORD = 'one'\n",
    "audited/inner/__init__.py": "",
    "audited/inner/main.py": "def extension(pi): pass\n",
    "audited/data.bin": "not hashed",
    "audited-1.2.dist-info/METADATA": "Metadata-Version: 2.1\nName: audited\nVersion: 1.2\n",
    "audited-1.2.dist-info/entry_points.txt": "[ppi.extensions]\nmain = audited.inner.main:extension\n",
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_digest(path: str | Path) -> str:
    return digest(Path(path).read_bytes())


async def test_opening_records_the_code_that_is_loaded(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "library"
    for name, content in PACKAGE.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    monkeypatch.syspath_prepend(folder)
    (entry_point,) = entry_points(group="ppi.extensions", name="main")
    code = "def extension(pi):\n    pass\n"
    file = write("one.py", code)
    write("broken.py", "raise ValueError\n")

    def two(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        def start(event: Any, ctx: ExtensionContext) -> None:
            pi.append_entry("mine")

    extensions = ("one.py", "broken.py", two, entry_point, print_nothing)
    server.reply(*anthropic_reply("One"))
    async with await opened(*extensions) as session:
        assert session.session_file
        assert not session.session_file.exists()
        await session.prompt("Go")
    path = session.session_file
    entries = read_all(path)
    # Before anything that an extension does.
    assert [entry["type"] for entry in entries[:5]] == [
        *("session", "model_change", "thinking_level_change", "custom", "custom")
    ]
    names = ["__init__.py", "helper.py", "inner/__init__.py", "inner/main.py"]
    listed = "".join(
        f"{file_digest(folder / 'audited' / name)}  {name}\n" for name in names
    )
    ours = {"source": __file__, "version": None}
    ours["sha256"] = file_digest(__file__)
    data = {
        "kind": "session_opened",
        "reason": "startup",
        "ppi": version("ppi-agent"),
        "extensions": [
            {
                "name": "one.py",
                "source": str(file),
                "version": None,
                "sha256": digest(code.encode()),
            },
            {"name": by(two), **ours},
            {
                "name": "audited:main",
                "source": str(folder / "audited"),
                "version": "1.2",
                "sha256": digest(listed.encode()),
            },
            {"name": by(print_nothing), **ours},
        ],
    }
    assert entries[3]["data"] == data
    assert entries[4]["customType"] == "mine"

    before = path.read_bytes()
    async with await opened(session_file=path):
        pass
    # A session that is only looked at stays as it is, and is not the latest one.
    assert path.read_bytes() == before
    copy = fork_session(path)
    server.reply(*anthropic_reply("Two"))
    async with await opened(session_file=copy) as session:
        await session.prompt("More")
    first, second = [
        entry["data"]
        for entry in read_all(copy)
        if entry.get("customType") == "ppi.audit"
    ]
    assert first == data
    assert second == data | {"extensions": []}


def print_nothing(pi: ExtensionAPI) -> None:
    """At module level, unlike the others."""


async def test_audit_is_kept_from_the_model_and_from_extensions(
    server: FakeServer,
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        pi.on("context")(lambda event, ctx: {"messages": event["messages"][:1]})

        @pi.on("session_start")
        def start(event: Any, ctx: ExtensionContext) -> None:
            with pytest.raises(ValueError, match="a type of your own"):
                pi.append_entry("ppi.audit", {"kind": "tool_blocked"})
            branch.extend(ctx.session.get_branch())

    branch: list[Any] = []
    events: list[Any] = []
    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))
    async with await opened(extension, on_event=events.append) as session:
        await session.prompt("Go")
        await session.prompt("More")
        assert all(message["role"] != "custom" for message in session.messages)
    assert [entry["kind"] for entry in audit(session)] == ["context_changed"]
    assert branch[-1]["data"]["kind"] == "session_opened"
    for text in (json.dumps(events), *(json.dumps(r.body) for r in server.requests)):
        assert "ppi.audit" not in text
        assert "context_changed" not in text


STORY = """
def extension(pi):
    @pi.on("tool_call")
    async def change(event, ctx):
        if "push" in event["input"]["command"]:
            return {"block": True}
        event["input"]["command"] = "echo changed"
        await ctx.ui.confirm("Run it?", "echo changed")

    @pi.on("tool_result")
    def result(event, ctx):
        raise ValueError
"""


def tell_a_story(server: FakeServer) -> Path:
    Path("story.py").write_text(STORY, encoding="utf-8")
    calls = [("bash", {"command": "echo hi"}), ("bash", {"command": "git push"})]
    server.reply(*anthropic_tools(*calls))
    server.reply(*anthropic_reply("Done"))
    done = run("-e", "story.py", "--mode", "json", "Go")
    assert done.returncode == 0, done.stderr
    assert "ppi.audit" not in done.stdout
    (path,) = (Path.home() / ".ppi" / "sessions").rglob("*.jsonl")
    return path


def test_documented_commands_read_the_audit(server: FakeServer) -> None:
    if not shutil.which("jq"):
        pytest.skip("jq is not installed")
    section = README.read_text(encoding="utf-8").partition("\n## Audit\n")[2]
    (block,) = re.findall(r"```sh\n(.*?)```", section.partition("\n## ")[0], re.DOTALL)
    commands = [line for line in block.splitlines() if line and line[0] != "#"]
    shutil.copy(tell_a_story(server), "session.jsonl")
    # As pi writes them, and as a crash leaves the file.
    with open("session.jsonl", "a", encoding="utf-8") as file:
        file.write('{"type":"message","id":"a","message":{"content":"ppi.audit"}}\n')
    results = []
    for command in commands:
        done = subprocess.run(
            command, shell=True, capture_output=True, check=False, text=True
        )
        assert (done.returncode, done.stderr) == (0, ""), command
        results.append([json.loads(line) for line in done.stdout.splitlines()])
    everything, ran_with, blocked, answers, failures, code = results
    assert [line[1] for line in everything] == [
        *("session_opened", "dialog", "tool_input_changed", "tool_blocked"),
        *("changed_input_ran", "handler_failed"),
    ]
    assert everything[2][2:] == ["story.py", "toolu_0"]
    assert ran_with == [["toolu_0", ["story.py"], {"command": "echo changed"}]]
    assert blocked == [["story.py", "toolu_1", "bash"]]
    assert answers == [["story.py", "Run it?", "echo changed", "no_user", None]]
    assert failures == [["story.py", "tool_result", "ValueError"]]
    assert code == [["story.py", None, digest(STORY.encode())]]


def test_pi_goes_on_with_an_audited_session(
    server: FakeServer, pi: tuple[Path, Path], tmp_path: Path
) -> None:
    copy = tmp_path / "copy.jsonl"
    shutil.copy(tell_a_story(server), copy)
    before = copy.read_bytes()
    server.reply(*anthropic_reply("Welcome"))
    args = (*pi, tmp_path / "project", server, "--session", str(copy), "-p", "Pi here")
    assert run_pi(*args) == "Welcome\n"
    assert copy.read_bytes().startswith(before)
    body = json.dumps(server.requests[-1].body)
    assert "Pi here" in body and "ppi.audit" not in body and "tool_blocked" not in body
