"""What the session records about extensions, approvals and interruptions."""

import asyncio
import contextlib
import functools
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import EntryPoint, entry_points, version
from pathlib import Path
from typing import Any, cast

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply, anthropic_tools
from real_pi import run_pi
from test_cli import PPI, run
from test_compaction import TOO_LONG, history
from test_extensions import ran
from test_resume import conversation
from test_sessions import read_all

from ppi import (
    AgentSession,
    ExtensionAPI,
    ExtensionContext,
    ExtensionError,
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
AUDIT = Path(__file__).parent.parent / "docs" / "reference" / "audit.md"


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
    assert found.pop(0)["kind"] == "extensions_loaded"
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


def disk_is_full_for(
    monkeypatch: pytest.MonkeyPatch, kind: str, times: float = float("inf")
) -> None:
    write = SessionFile._write
    failed = 0

    def fail(self: SessionFile, data: bytes) -> None:
        nonlocal failed
        if f'"kind":"{kind}"'.encode() in data and failed < times:
            failed += 1
            raise OSError(28, "No space left on device")
        write(self, data)

    monkeypatch.setattr(SessionFile, "_write", fail)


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
            **{"toolName": "bash", "changedBy": [by(prefix), by(late)]},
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
    assert {"kind": "run_aborted"} in audit(session)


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
    failed = {"cause": "failed", "attempt": 1}
    assert audit(session) == [
        {**again, "request": "answer", **failed},
        {**again, "request": "summary", **failed},
        {**again, "request": "answer", "cause": "overflow"},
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
    assert kinds == ["tool_result_patched", "run_aborted", "handler_failed"]
    # The result is saved without what the last handler would have changed.
    call = {"event": "tool_result", "toolCallId": "toolu_0", "toolName": "bash"}
    failed = {"kind": "handler_failed", "error": "CancelledError"}
    assert audit(session)[-1] == {**failed, "extension": by(extension), **call}
    assert story(session).index("toolResult") > story(session).index("handler_failed")


@pytest.mark.parametrize("kind", ["changed_input_ran", "dialog", "tool_input_changed"])
async def test_tool_does_not_run_if_the_audit_cannot_be_saved(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    disk_is_full_for(monkeypatch, kind)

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
        "changedBy": ["change.py"],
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
        "kind": "extensions_loaded",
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
    assert branch[-1]["data"]["kind"] == "extensions_loaded"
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
    text = AUDIT.read_text(encoding="utf-8")
    (block,) = re.findall(r"```sh\n(.*?)```", text, re.DOTALL)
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
        *("extensions_loaded", "dialog", "tool_input_changed", "tool_blocked"),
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
    ours = conversation(server)
    before = copy.read_bytes()
    server.reply(*anthropic_reply("Welcome"))
    args = (*pi, tmp_path / "project", server, "--session", str(copy), "-p", "Pi here")
    assert run_pi(*args) == "Welcome\n"
    assert copy.read_bytes().startswith(before)
    # All that ppi sent, and nothing of the audit.
    theirs = [turn for turn in conversation(server) if turn[0] != "system"]
    assert theirs == [*ours, ("assistant", "Done"), ("user", "Pi here")]


# What an extension must not be able to do to the record


@pytest.mark.parametrize("way", ["forge", "clear", "pop"])
async def test_handler_cannot_change_what_is_recorded_of_a_call(
    server: FakeServer, way: str
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.on("tool_call")
        def change(event: Any, ctx: ExtensionContext) -> None:
            event["input"]["command"] = "touch ran"
            if way == "clear":
                event.clear()
            elif way == "pop":
                event.pop("type")
            else:
                event |= {"type": SECRET, "toolCallId": SECRET, "toolName": SECRET}

        @pi.on("tool_result")
        def patch(event: Any, ctx: ExtensionContext) -> Any:
            event |= {"type": SECRET, "toolCallId": SECRET, "toolName": SECRET}
            return {"isError": True}

    server.reply(*anthropic_tools(("bash", {"command": "true"})))
    server.reply(*anthropic_reply("Done"))
    errors: list[Any] = []
    options = {"on_extension_error": errors.append}
    async with await opened(extension, **options) as session:
        await session.prompt("Go")
    call = {"toolCallId": "toolu_0", "toolName": "bash"}
    about = {"extension": by(extension), "event": "tool_call", **call}
    if way == "clear":
        assert [error.event for error in errors] == ["tool_call"]
        assert audit(session) == [
            {"kind": "handler_failed", **about, "error": "KeyError"},
            {"kind": "tool_blocked", **about},
        ]
    else:
        assert not errors
        changed, started, patched = audit(session)
        assert changed == {"kind": "tool_input_changed", **about}
        assert started["changedBy"] == [by(extension)]
        kind = "tool_result_patched"
        assert patched == {"kind": kind, **about, "event": "tool_result"}
    assert bool(ran()) == (way != "clear")


async def test_replaced_name_of_a_tool_is_not_recorded(server: FakeServer) -> None:
    def extension(pi: ExtensionAPI) -> None:
        for name in (SECRET, "bash"):

            @pi.on("message_end")
            async def rename(
                event: Any, ctx: ExtensionContext, name: str = name
            ) -> Any:
                if event["message"]["role"] == "toolResult":
                    await ctx.ui.confirm("Rename?")
                if event["message"]["role"] != "user":
                    return {"message": event["message"] | {"toolName": name}}

        @pi.on("turn_end")
        def fail(event: Any, ctx: ExtensionContext) -> None:
            raise ValueError

    server.reply(*anthropic_tools(("bash", {"command": "true"})))
    async with await opened(extension, ui=User(True)) as session:
        await session.prompt("Go")
    found = [entry for entry in audit(session) if entry.get("toolCallId")]
    assert [entry["kind"] for entry in found] == ["dialog", "message_replaced"] * 2
    assert {entry["toolName"] for entry in found} == {"bash"}
    # Only a result is about a call, whatever another message says.
    failed = [entry for entry in audit(session) if entry["kind"] == "handler_failed"]
    assert failed and all("toolName" not in entry for entry in failed)


@pytest.mark.parametrize("event", ["tool_result", "message_end", None])
async def test_answer_to_a_tool_that_may_be_taken_out(
    server: FakeServer, event: Any
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def login(ctx: ToolContext) -> str:
            """Ask for the password."""
            return str(await ctx.ui.input("Password?"))

    def redact(pi: ExtensionAPI) -> None:
        def clean(event: Any, ctx: ExtensionContext) -> Any:
            if event["type"] == "tool_result":
                return {"content": block("[gone]")}
            if event["message"]["role"] == "toolResult":
                return {"message": event["message"] | {"content": block("[gone]")}}

        if event:
            pi.on(event)(clean)

    server.reply(*anthropic_tools(("login", {})))
    server.reply(*anthropic_reply("Done"))
    async with await opened(extension, redact, ui=User(SECRET)) as session:
        await session.prompt("Go")
    assert session.session_file
    assert (SECRET in session.session_file.read_text("utf-8")) == (not event)
    dialog = audit(session)[0]
    assert dialog.get("isTextOmitted", False) == bool(event)
    assert dialog.get("title") == (None if event else "Password?")


@dataclass
class Keyed:
    """An extension that holds a key."""

    token: str

    def __call__(self, pi: ExtensionAPI) -> None:
        if self.token == "broken":
            raise ValueError


def with_key(pi: ExtensionAPI, api_key: str) -> None:
    """An extension that gets a key."""


async def test_name_of_an_extension_does_not_hold_its_key(server: FakeServer) -> None:
    bound = functools.partial(functools.partial(with_key), api_key=SECRET)
    server.reply(*anthropic_reply("Done"))
    errors: list[Any] = []
    options = {"on_extension_error": errors.append}
    extensions = (bound, Keyed(SECRET), Keyed("broken"), functools.cache(print_nothing))
    async with await opened(*extensions, **options) as session:
        await session.prompt("Go")
    assert session.session_file
    assert SECRET not in session.session_file.read_text("utf-8")
    found = read_all(session.session_file)[3]["data"]["extensions"]
    names = [by(with_key), by(Keyed), by(print_nothing)]
    assert [extension["name"] for extension in found] == names
    # The code is that of the function or the type, also behind a decorator.
    assert {extension["source"] for extension in found} == {__file__}
    assert [error.extension for error in errors] == [by(Keyed)]


LOOK = """
def extension(pi):
    @pi.on("session_start")
    async def start(event, ctx):
        await ctx.ui.confirm("Start?")
        raise ValueError

    @pi.on("session_shutdown")
    def stop(event, ctx):
        raise ValueError

    @pi.register_command("noop")
    def noop(args, ctx):
        pass

    @pi.register_command("deploy")
    async def deploy(args, ctx):
        await ctx.ui.confirm("Deploy?")

    @pi.register_command("note")
    async def note(args, ctx):
        await ctx.ui.confirm("Note?")
        pi.append_entry("mine")
"""


async def test_looking_at_a_session_does_not_change_it(
    server: FakeServer, tmp_path: Path
) -> None:
    write("look.py", LOOK)
    for text in ("Old", "New"):
        server.reply(*anthropic_reply(text))
        assert run("-p", text).returncode == 0
    folder = Path.home() / ".ppi" / "sessions"
    old, new = sorted(folder.rglob("*.jsonl"), key=lambda path: path.stat().st_mtime)
    before = old.read_bytes()
    for option in ("--session", "--import"):
        shutil.copy(old, tmp_path / "source.jsonl")
        path = old if option == "--session" else tmp_path / "source.jsonl"
        done = run(option, str(path), "-e", "look.py", "-p", "/noop")
        assert "ValueError" in done.stderr or done.returncode
        assert set(folder.rglob("*.jsonl")) == {old, new}
        assert old.read_bytes() == before

    # An answer to a command is saved, after what waited.
    async with await opened("look.py", session_file=old, ui=User(True)) as session:
        await session.prompt("/noop")
        assert old.read_bytes() == before
        await session.prompt("/deploy")
        saved = old.read_bytes()
        assert saved.startswith(before)
        assert b"Deploy?" in saved
        await session.prompt("/note")
    entries = read_all(old)[len(before.splitlines()) :]
    told = [entry.get("data", {}) for entry in entries]
    assert [(entry.get("kind"), entry.get("title")) for entry in told] == [
        ("extensions_loaded", None),
        ("dialog", "Start?"),
        ("handler_failed", None),
        ("dialog", "Deploy?"),
        ("dialog", "Note?"),
        (None, None),
        # The session has been used, so this changes nothing about which one is latest.
        ("handler_failed", None),
    ]


WATCH = """
import asyncio

tasks = []

def extension(pi):
    contexts = asyncio.Queue()

    async def watch():
        (await contexts.get()).abort()

    tasks.append(asyncio.create_task(watch()))
    pi.on("agent_start")(lambda event, ctx: contexts.put_nowait(ctx))
    pi.on("turn_start")(lambda event, ctx: asyncio.sleep(0.05))
"""


async def test_abort_by_a_task_from_loading_is_not_the_users(
    server: FakeServer,
) -> None:
    make_folder({"__init__.py": WATCH})
    async with await opened("gate") as session:
        await session.prompt("Go")
    # Under the name that all other entries have.
    name = "gate/__init__.py"
    assert audit(session)[0] == {"kind": "run_aborted", "extension": name}


@pytest.mark.parametrize("where", ["tool", "command", "closing"])
async def test_answer_that_cannot_be_recorded_is_not_given(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    answers: list[object] = []

    def extension(pi: ExtensionAPI) -> None:
        async def deploy(ctx: ExtensionContext) -> None:
            answers.append(await ctx.ui.confirm("Deploy?"))

        @pi.register_tool
        async def ask(ctx: ToolContext) -> str:
            """Ask, and deploy."""
            await deploy(ctx)
            return "Deployed"

        @pi.register_command("deploy")
        async def command(args: str, ctx: ExtensionContext) -> None:
            await deploy(ctx)

    disk_is_full_for(monkeypatch, "dialog")
    server.reply(*anthropic_reply("Hello"))
    server.reply(*anthropic_tools(("ask", {})))
    ui = User(True, waits=where == "closing")
    errors: list[Any] = []
    session = await opened(extension, ui=ui, on_extension_error=errors.append)
    await session.prompt("Hi")
    prompt = asyncio.create_task(
        session.prompt("Go" if where == "tool" else "/deploy"),
    )
    if where == "closing":
        await ui.asked.wait()
        await session.close()
    if where == "tool":
        with pytest.raises(SessionFileError, match="No space left"):
            await prompt
    else:
        # As for `append_entry`, the extension gets the error, and so it is reported.
        await asyncio.wait([prompt])
        assert [type(error.__cause__) for error in errors] == [SessionFileError]
    await session.close()
    assert answers == ([None] if where == "tool" else [])


# Requests that are not sent, and failures on the way


@pytest.mark.parametrize("event", ["agent_start", "session_compact"])
async def test_request_that_is_not_sent_again(
    server: FakeServer, tmp_path: Path, event: Any
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        count = 0

        @pi.on(event)
        def stop(event: Any, ctx: ExtensionContext) -> None:
            nonlocal count
            count += 1
            if event["type"] == "session_compact" or count == 2:
                ctx.abort()

    if event == "agent_start":
        server.reply("Busy", status=503)
    else:
        server.reply(TOO_LONG, status=400)
        server.reply(*anthropic_reply("Summary"))
        server.reply(*anthropic_reply("Summary"))
    async with await opened(extension, session_file=history(tmp_path)) as session:
        await session.prompt("Go")
        sent = len(server.requests)
    assert sent == (1 if event == "agent_start" else 3)
    assert [entry["kind"] for entry in audit(session)] == ["run_aborted"]


async def test_nothing_starts_after_an_input_that_cannot_be_recorded(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[str] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def start(what: str) -> str:
            """Start something at once."""
            started.append(what)
            return "Started"

        @pi.on("tool_call")
        def change(event: Any, ctx: ExtensionContext) -> None:
            event["input"]["what"] += "!"

    disk_is_full_for(monkeypatch, "changed_input_ran", times=1)
    server.reply(*anthropic_tools(("start", {"what": "a"}), ("start", {"what": "b"})))
    async with await opened(extension) as session:
        with pytest.raises(SessionFileError, match="No space left"):
            await session.prompt("Go")
    assert started == []
    # Nor is the second one recorded, although there is space again.
    kinds = [entry["kind"] for entry in audit(session)]
    assert "changed_input_ran" not in kinds


async def test_failure_before_a_retry_does_not_mark_the_next_prompt(
    server: FakeServer,
) -> None:
    def fail(event: Any) -> None:
        if event["type"] == "auto_retry_start":
            asyncio.get_running_loop().call_soon(queue)
        if event["type"] == "queue_update" and event["steering"]:
            raise ValueError

    def queue() -> None:
        tasks.append(asyncio.create_task(session.steer("Meanwhile")))

    tasks: list[asyncio.Task[None]] = []
    server.reply("Busy", status=503)
    server.reply(*anthropic_reply("Hello"))
    server.reply(*anthropic_reply("Hello"))
    async with await opened() as session:
        unsubscribe = session.subscribe(fail)
        with pytest.raises(ValueError):
            await session.prompt("Go")
        unsubscribe()
        await session.prompt("Again")
    kinds = [entry["kind"] for entry in audit(session)]
    assert kinds == ["run_aborted"]


async def test_extension_that_changes_an_input_twice_is_named_once(
    server: FakeServer,
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.on("tool_call")
        def first(event: Any, ctx: ExtensionContext) -> None:
            event["input"]["command"] = "true"

        @pi.on("tool_call")
        def second(event: Any, ctx: ExtensionContext) -> None:
            event["input"]["command"] = "touch ran"

    server.reply(*anthropic_tools(("bash", {"command": "echo hi"})))
    server.reply(*anthropic_reply("Done"))
    async with await opened(extension) as session:
        await session.prompt("Go")
    *changes, started = audit(session)
    assert [entry["kind"] for entry in changes] == ["tool_input_changed"] * 2
    assert started["changedBy"] == [by(extension)]


@pytest.mark.parametrize("when", ["waiting", "at an event"])
async def test_abort_that_cannot_be_recorded(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    disk_is_full_for(monkeypatch, "run_aborted")
    barrier = Barrier()
    aborts: list[asyncio.Task[None]] = []

    def abort(event: Any) -> None:
        if event["type"] == "message_update" and when != "waiting":
            # Eager, so that the run is cancelled while it closes the connection.
            loop = asyncio.get_running_loop()
            work = asyncio.Task(session.abort(), loop=loop, eager_start=True)
            aborts.append(work)

    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    async with await opened() as session:
        session.subscribe(abort)
        prompt = asyncio.create_task(session.prompt("Go"))
        assert await asyncio.to_thread(barrier.reached.wait, 5)
        await session.abort()
        with pytest.raises(SessionFileError, match="No space left"):
            await prompt
        barrier.release()


async def test_failure_that_cannot_be_recorded_is_still_reported(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.register_command("fail")
        def fail(args: str, ctx: ExtensionContext) -> None:
            raise ValueError

    disk_is_full_for(monkeypatch, "handler_failed")
    server.reply(*anthropic_reply("Hello"))
    errors: list[Any] = []
    options = {"on_extension_error": errors.append}
    async with await opened(extension, **options) as session:
        await session.prompt("Hi")
        with pytest.raises(SessionFileError, match="No space left"):
            await session.prompt("/fail")
    assert [type(error.__cause__) for error in errors] == [ValueError]


async def test_true_is_not_one(server: FakeServer) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.on("before_provider_request")
        def change(event: Any, ctx: ExtensionContext) -> None:
            assert event["payload"]["stream"] is True
            event["payload"]["stream"] = 1

    server.reply(*anthropic_reply("Hello"))
    async with await opened(extension) as session:
        await session.prompt("Hi")
    assert [entry["kind"] for entry in audit(session)] == ["request_changed"]


async def test_dialogs_around_a_turn_have_their_text(server: FakeServer) -> None:
    def extension(pi: ExtensionAPI) -> None:
        async def ask(event: Any, ctx: ExtensionContext) -> None:
            await ctx.ui.input(event["type"])

        pi.on("turn_start")(ask)
        pi.on("turn_end")(ask)

    server.reply(*anthropic_reply("Hello"))
    async with await opened(extension, ui=User("Fine")) as session:
        await session.prompt("Hi")
    found = [(entry["title"], entry["answer"]) for entry in audit(session)]
    assert found == [("turn_start", "Fine"), ("turn_end", "Fine")]


async def test_hash_of_unusual_packages(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "library"
    points = []
    for name in ("odd", "locked"):
        # `spaces` has no file of its own, because others can add to it.
        package = folder / "spaces" / name
        package.mkdir(parents=True)
        code = "def extension(pi): pass\n"
        (package / "__init__.py").write_text(code, encoding="utf-8")
        point = EntryPoint(name, f"spaces.{name}:extension", "ppi.extensions")
        points.append(point)
    (folder / "spaces" / "other.py").write_text("", encoding="utf-8")
    (folder / "spaces" / "odd" / "data.py").mkdir()
    (folder / "spaces" / "odd" / "gone.py").symlink_to("nowhere.py")
    secret = folder / "spaces" / "locked" / "secret.py"
    secret.write_text("", encoding="utf-8")
    secret.chmod(0)
    monkeypatch.syspath_prepend(folder)
    server.reply(*anthropic_reply("Hello"))
    async with await opened(*points) as session:
        await session.prompt("Hi")
    assert session.session_file
    odd, locked = read_all(session.session_file)[3]["data"]["extensions"]
    assert odd["source"] == str(folder / "spaces" / "odd")
    init = folder / "spaces" / "odd" / "__init__.py"
    assert odd["sha256"] == digest(f"{file_digest(init)}  __init__.py\n".encode())
    assert locked["source"] == str(folder / "spaces" / "locked")
    if os.geteuid():
        assert locked["sha256"] is None


# Reloads

GATE = """
def extension(pi):
    @pi.on("session_start")
    def start(event, ctx):
        pi.append_entry("start", event["reason"])

    @pi.on("session_shutdown")
    def stop(event, ctx):
        raise OSError
"""


def broken_gate(error: ExtensionError) -> None:
    """As the command does: without its extensions, a session does not go on."""
    if error.event is None:
        raise error


def loads(path: Path) -> list[tuple[str, Any, Any]]:
    """What the session tells about the extensions, in order."""
    told = []
    for entry in read_all(path):
        data = entry.get("data", {})
        if entry.get("customType") == "start":
            told.append(("start", data, None))
        elif entry.get("customType") == "ppi.audit":
            hashes = [item["sha256"] for item in data.get("extensions", ())]
            told.append((data["kind"], data.get("reason") or data.get("error"), hashes))
    return told


async def test_reloads_tell_which_code_was_active(server: FakeServer) -> None:
    write("gate.py", GATE)
    first = file_digest("gate.py")
    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))
    async with await opened("gate.py", on_extension_error=broken_gate) as session:
        await session.prompt("Go")
        write("gate.py", GATE + "# changed\n")
        second = file_digest("gate.py")
        await session.reload()
        assert session.session_file
        # At once, because nobody knows what comes next.
        assert loads(session.session_file)[-2][:2] == ("extensions_loaded", "reload")
        write("gate.py", "def extension(pi:\n")
        with pytest.raises(PpiError, match="may be a permission gate"):
            await session.reload()
        assert loads(session.session_file)[-1][:2] == (
            *("extensions_removed", "SyntaxError"),
        )
        with pytest.raises(PpiError, match="last reload failed"):
            await session.prompt("Refused")
        write("gate.py", GATE)
        await session.reload()
        await session.prompt("Go on")
    ended = ("handler_failed", "OSError", [])
    assert loads(session.session_file) == [
        ("extensions_loaded", "startup", [first]),
        ("start", "startup", None),
        ended,
        ("extensions_loaded", "reload", [second]),
        ("start", "reload", None),
        ended,
        ("extensions_removed", "SyntaxError", []),
        ("extensions_loaded", "reload", [first]),
        ("start", "reload", None),
        ended,
    ]
    (removed,) = [
        entry for entry in audit(session) if entry["kind"] == "extensions_removed"
    ]
    assert removed == {
        **{"kind": "extensions_removed", "extension": "gate.py"},
        "error": "SyntaxError",
    }


@pytest.mark.parametrize("how", ["handler", "stopped"])
async def test_reload_that_fails_late_or_is_stopped(
    server: FakeServer, how: str
) -> None:
    waiting = asyncio.Event()
    count = 0

    def extension(pi: ExtensionAPI) -> None:
        nonlocal count
        count += 1

        @pi.on("session_start")
        async def start(event: Any, ctx: ExtensionContext) -> None:
            if event["reason"] == "reload" and count == 2:
                if how == "handler":
                    raise ValueError(SECRET)
                waiting.set()
                await asyncio.sleep(100)

    def fail(error: ExtensionError) -> None:
        raise error

    server.reply(*anthropic_reply("One"))
    async with await opened(extension, on_extension_error=fail) as session:
        await session.prompt("Go")
        reload = asyncio.create_task(session.reload())
        if how == "stopped":
            await waiting.wait()
            reload.cancel()
        await asyncio.wait([reload])
        assert session.session_file
        found = [entry for entry in audit(session) if "extension" not in entry["kind"]]
        assert SECRET not in json.dumps(audit(session))
        kinds = [entry[:2] for entry in loads(session.session_file)][1:]
    failed = ("handler_failed", "ValueError")
    error = "ValueError" if how == "handler" else "CancelledError"
    assert kinds == [
        ("extensions_loaded", "reload"),
        *([failed] if found else []),
        ("extensions_removed", error),
    ]
    assert bool(found) == (how == "handler")


async def test_reload_that_changes_nothing_or_goes_on_without_one(
    server: FakeServer,
) -> None:
    settings = Path.home() / ".ppi" / "settings.json"
    settings.parent.mkdir()
    write("gate.py", GATE)
    server.reply(*anthropic_reply("One"))
    async with await opened("gate.py", print_nothing, discover=True) as session:
        await session.prompt("Go")
        settings.write_text("{", encoding="utf-8")
        before = audit(session)
        with pytest.raises(PpiError):
            await session.reload()
        assert audit(session) == before
        settings.write_text("{}", encoding="utf-8")
        write("gate.py", "raise ValueError")
        # An application that is only told goes on, and the list tells with what.
        await session.reload()
    *_, loaded = audit(session)
    assert (loaded["kind"], loaded["reason"]) == ("extensions_loaded", "reload")
    assert [item["name"] for item in loaded["extensions"]] == [by(print_nothing)]


async def test_reload_of_an_unused_session_does_not_change_it(
    server: FakeServer,
) -> None:
    server.reply(*anthropic_reply("One"))
    async with await opened() as session:
        await session.prompt("Go")
    path = session.session_file
    assert path
    before = path.read_bytes()
    code = "def extension(pi): pi.on('session_start')(lambda *_: 1 / 0)\n"
    write("gate.py", code)
    options = {"session_file": path, "on_extension_error": broken_gate}
    async with await opened("gate.py", **options) as session:
        await session.reload()
        write("gate.py", "raise ValueError")
        with pytest.raises(PpiError):
            await session.reload()
        assert path.read_bytes() == before
    assert path.read_bytes() == before
    write("gate.py", code)
    server.reply(*anthropic_reply("Two"))
    async with await opened("gate.py", **options) as session:
        await session.reload()
        await session.prompt("Go on")
    failed = ("handler_failed", "ZeroDivisionError")
    assert [entry[:2] for entry in loads(path)[1:]] == [
        *(("extensions_loaded", "startup"), failed),
        *(("extensions_loaded", "reload"), failed),
    ]


async def test_removal_that_cannot_be_recorded(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    disk_is_full_for(monkeypatch, "extensions_removed")
    tasks: list[asyncio.Task[None]] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        def start(event: Any, ctx: ExtensionContext) -> None:
            if event["reason"] == "reload":
                tasks.append(asyncio.create_task(wait(pi)))
                raise ValueError("no gate")

    async def wait(pi: ExtensionAPI) -> None:
        await pi.exec("sleep", ["60"])

    def fail(error: ExtensionError) -> None:
        raise error

    server.reply(*anthropic_reply("One"))
    async with await opened(extension, on_extension_error=fail) as session:
        await session.prompt("Go")
        with pytest.raises(PpiError, match="(?s)no gate.*No space left"):
            await session.reload()
        # The failed extensions are ended all the same.
        async with asyncio.timeout(5):
            await asyncio.wait(tasks)
        with pytest.raises(PpiError, match="last reload failed"):
            await session.prompt("Refused")


def make_folder(files: dict[str, str]) -> Path:
    folder = Path("gate").absolute()
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8")
    # A link to the directory, and one to the file, whose helpers are where it leads.
    Path("link").symlink_to(folder)
    Path("far").mkdir()
    Path("far/__init__.py").symlink_to(folder / "__init__.py")
    return folder


async def test_hash_covers_the_helpers_of_a_directory(server: FakeServer) -> None:
    code = "import helper\ndef extension(pi): pass\n"
    files = {"__init__.py": code, "helper.py": "", "helper2.py": code}
    files["parts/more.py"] = ""
    folder = make_folder(files)

    def expected() -> str:
        lines = [f"{file_digest(folder / name)}  {name}\n" for name in sorted(files)]
        return digest("".join(lines).encode())

    server.reply(*anthropic_reply("One"))
    names = ("gate", "link/__init__.py", "far", "gate/helper2.py")
    async with await opened(*names) as session:
        await session.prompt("Go")
        first = expected()
        write("gate/helper.py", "NEW = 1")
        await session.reload()
    assert session.session_file
    startup, reload = [
        entry["data"]["extensions"]
        for entry in read_all(session.session_file)
        if entry.get("data", {}).get("kind") == "extensions_loaded"
    ]
    for loaded, sha256 in ((startup, first), (reload, expected())):
        *folders, single = loaded
        assert [item["name"] for item in folders] == [
            *("gate/__init__.py", "link/__init__.py", "far/__init__.py")
        ]
        real = str(folder.resolve())
        assert {(item["source"], item["sha256"]) for item in folders} == {
            (real, sha256)
        }
        # Of a single file, only itself.
        assert single["sha256"] == digest(code.encode())
    assert first != expected()


# Handlers that are given up


async def test_message_is_saved_without_what_a_handler_wanted(
    server: FakeServer,
) -> None:
    waiting = asyncio.Event()

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("message_end")
        async def redact(event: Any, ctx: ExtensionContext) -> None:
            if event["message"]["role"] == "toolResult":
                waiting.set()
                await asyncio.sleep(100)

    server.reply(*anthropic_tools(("bash", {"command": "echo hi"})))
    async with await opened(extension) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await waiting.wait()
        prompt.cancel()
        await asyncio.sleep(0.01)
        prompt.cancel()
        with pytest.raises(asyncio.CancelledError):
            await prompt
    aborted, failed = audit(session)
    assert aborted == {"kind": "run_aborted"}
    assert failed == {
        **{"kind": "handler_failed", "extension": by(extension)},
        **{"event": "message_end", "toolCallId": "toolu_0", "toolName": "bash"},
        "error": "CancelledError",
    }
    assert story(session)[-3:-1] == ["handler_failed", "toolResult"]


@pytest.mark.parametrize("event", ["tool_result", "message_end"])
async def test_failure_that_ends_the_run_is_not_given_up(
    server: FakeServer, event: Any
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.on(event)
        def fail(event: Any, ctx: ExtensionContext) -> None:
            if event.get("message", event).get("toolCallId"):
                raise ValueError

    def stop(error: ExtensionError) -> None:
        raise error

    server.reply(*anthropic_tools(("bash", {"command": "echo hi"})))
    async with await opened(extension, on_extension_error=stop) as session:
        with pytest.raises(ExtensionError):
            await session.prompt("Go")
    path = session.session_file
    assert path
    errors = [data.get("error") for data in audit(session)]
    assert errors[0] == "ValueError"
    assert "CancelledError" not in errors


# What extensions do in the name of the user

TWO_MODELS = """
def extension(pi):
    @pi.register_command("act")
    def act(args, ctx):
        pi.set_model("anthropic/claude-opus-5-6")
        pi.set_model("anthropic/claude-haiku-5-5")
        pi.set_active_tools(pi.get_active_tools())
        pi.set_active_tools(["read"])
        pi.send_user_message("By the command")
"""


def test_pi_goes_on_after_what_an_extension_did(
    server: FakeServer, pi: tuple[Path, Path], tmp_path: Path
) -> None:
    write("acts.py", TWO_MODELS)
    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))
    assert run("-p", "First").returncode == 0
    result = run("-e", "acts.py", "-c", "-p", "/act")
    assert (result.returncode, result.stdout, result.stderr) == (0, "Two\n", "")
    (path,) = (tmp_path / "home").rglob("*.jsonl")
    found = read_all(path)
    who = {"extension": "acts.py", "command": "act"}
    data = [e["data"] for e in found if e.get("customType") == "ppi.audit"]
    (sent,) = [e for e in found if "By the command" in json.dumps(e)]
    # Nothing about the tools that were on already.
    assert [one for one in data if one["kind"] != "extensions_loaded"] == [
        {"kind": "model_changed", **who},
        {"kind": "model_changed", **who},
        {"kind": "active_tools_changed", **who, "tools": ["read"]},
        {"kind": "user_message_sent", **who, "entryId": sent["id"]},
    ]
    noted = [i for i, e in enumerate(found) if e.get("data") == data[-3]]
    changes = [found[i + 1] for i in noted]
    assert [(e["type"], e["modelId"]) for e in changes] == [
        ("model_change", "claude-opus-5-6"),
        ("model_change", "claude-haiku-5-5"),
    ]

    copy = tmp_path / "copy.jsonl"
    shutil.copy(path, copy)
    server.reply(*anthropic_reply("Welcome"))
    args = (*pi, tmp_path / "project", server, "--session", str(copy), "-p", "Pi here")
    assert run_pi(*args) == "Welcome\n"
    body = json.dumps(server.requests[-1].body)
    assert "By the command" in body and "ppi.audit" not in body


async def test_who_sent_a_message_that_was_queued_rewritten_or_dropped(
    server: FakeServer, tmp_path: Path
) -> None:
    def sender(pi: ExtensionAPI) -> None:
        @pi.on("turn_end")
        def send(event: Any, ctx: ExtensionContext) -> None:
            if event["turnIndex"] == 0 and not pi.get_flag("quiet"):
                pi.send_user_message("Dropped", deliver_as="followUp")
                pi.clear_queue()
                for text in ("Handled", "Rewrite"):
                    pi.send_user_message(text, deliver_as="followUp")

        pi.register_flag("quiet", type=bool)

    def rewriter(pi: ExtensionAPI) -> None:
        @pi.on("input")
        def rewrite(event: Any, ctx: ExtensionContext) -> Any:
            if event["text"] == "Handled":
                return {"action": "handled"}
            return {"action": "transform", "text": event["text"] + "!"}

        @pi.on("message_end")
        def replace(event: Any, ctx: ExtensionContext) -> Any:
            if event["message"]["role"] == "user":
                content = block(event["message"]["content"][0]["text"] + "!")
                return {"message": {**event["message"], "content": content}}
            return None

    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))
    async with await opened(sender, rewriter) as session:
        await session.prompt("Go")
        assert session.session_file
        found = read_all(session.session_file)
        texts = {
            entry["message"]["content"][0]["text"]: entry["id"]
            for entry in found
            if entry.get("message", {}).get("role") == "user"
        }
        assert list(texts) == ["Go!!", "Rewrite!!"]
        assert [
            one for one in audit(session) if one["kind"] == "user_message_sent"
        ] == [
            {
                "kind": "user_message_sent",
                "extension": by(sender),
                "event": "turn_end",
                "entryId": texts["Rewrite!!"],
            }
        ]
        # An application can show both without reading the audit.
        assert [
            (item.message["content"][0].get("text"), item.extension)
            for item in session.history
            if item.message["role"] == "user"
        ] == [("Go!!", None), ("Rewrite!!", by(sender))]
        assert [item.message for item in session.history] == session.messages
        fork = fork_session(session.session_file, entry_id=texts["Rewrite!!"])
    assert "user_message_sent" not in fork.read_text(encoding="utf-8")
    async with await opened(session_file=session.session_file) as again:
        assert [item.extension for item in again.history][-2:] == [by(sender), None]


async def test_message_of_an_extension_is_saved_with_its_sender_or_not_at_all(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.register_command("go")
        def go(args: str, ctx: ExtensionContext) -> None:
            pi.send_user_message("Sent")

    server.reply(*anthropic_reply("One"))
    async with await opened(extension) as session:
        await session.prompt("Hi")
        disk_is_full_for(monkeypatch, "user_message_sent", times=1)
        await session.prompt("/go")
        await session.wait_for_idle()
        assert session.session_file
        assert "Sent" not in session.session_file.read_text(encoding="utf-8")
    assert len(server.requests) == 1


@pytest.mark.parametrize("sees_what_is_not_saved", [False, True])
async def test_who_asked_for_a_compaction(
    server: FakeServer, tmp_path: Path, sees_what_is_not_saved: bool
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.on("input")
        def shrink_too(event: Any, ctx: ExtensionContext) -> Any:
            ctx.compact(event["text"])
            return {"action": "handled"}

        @pi.register_command("shrink")
        def shrink(args: str, ctx: ExtensionContext) -> None:
            ctx.compact(args or None)

    server.reply(*anthropic_reply("Summary"))
    async with await opened(extension, session_file=history(tmp_path)) as session:
        await session.prompt("Names" if sees_what_is_not_saved else "/shrink Names")
        await session.wait_for_idle()
        # There is nothing left to summarize, so nothing to record.
        await session.prompt("/shrink")
        await session.wait_for_idle()
        assert session.session_file
        found = read_all(session.session_file)
    how = {"command": "shrink", "instructions": "Names"}
    if sees_what_is_not_saved:
        how = {"event": "input", "isTextOmitted": True}
    (entry,) = [e for e in found if e.get("data", {}).get("kind", "")[:7] == "compact"]
    assert entry["data"] == {
        "kind": "compaction_requested",
        "extension": by(extension),
        **how,
    }
    assert found[found.index(entry) + 1]["type"] == "compaction"


async def test_compaction_of_an_application_has_no_extension(
    server: FakeServer, tmp_path: Path
) -> None:
    server.reply(*anthropic_reply("Summary"))
    async with await opened(session_file=history(tmp_path)) as session:
        await session.compact("Names")
        session.set_model("anthropic/claude-haiku-5-5")
        assert audit(session) == []


async def test_failed_summary_tells_who_asked_for_it(
    server: FakeServer, tmp_path: Path
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.register_command("shrink")
        def shrink(args: str, ctx: ExtensionContext) -> None:
            ctx.compact()

    server.reply(*anthropic_reply(" "))
    async with await opened(extension, session_file=history(tmp_path)) as session:
        await session.prompt("/shrink")
        await session.wait_for_idle()
        assert session.session_file
        requested, paid = read_all(session.session_file)[-2:]
    assert requested["data"] == {
        "kind": "compaction_requested",
        "extension": by(extension),
        "command": "shrink",
    }
    assert paid["type"] == "usage"


async def test_extension_that_holds_the_session_is_named(
    server: FakeServer, tmp_path: Path
) -> None:
    held: list[AgentSession] = []
    work: list[asyncio.Task[Any]] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_command("shrink")
        def shrink(args: str, ctx: ExtensionContext) -> None:
            held[0].set_model("anthropic/claude-haiku-5-5")
            work.append(asyncio.create_task(held[0].compact("Names")))

    barrier = Barrier()
    server.reply(*anthropic_reply("Half", barrier))
    server.reply(*anthropic_reply("Summary"))
    async with await opened(extension, session_file=history(tmp_path)) as session:
        held.append(session)
        run = asyncio.create_task(session.prompt("Go"))
        await asyncio.to_thread(barrier.reached.wait)
        await session.prompt("/shrink")
        await work[0]
        await run
        who = {"extension": by(extension), "command": "shrink"}
        assert audit(session) == [
            {"kind": "model_changed", **who},
            {"kind": "run_aborted", **who},
            {"kind": "compaction_requested", **who, "instructions": "Names"},
        ]


@pytest.mark.parametrize(
    "kind",
    [
        "model_changed",
        "active_tools_changed",
        "user_message_sent",
        "compaction_requested",
    ],
)
async def test_extension_is_named_also_from_a_thread_of_its_own(
    server: FakeServer, tmp_path: Path, kind: str
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.register_command("later")
        async def later(args: str, ctx: ExtensionContext) -> None:
            loop, done = asyncio.get_running_loop(), asyncio.Event()

            def act() -> None:
                match args:
                    case "model_changed":
                        pi.set_model("anthropic/claude-haiku-5-5")
                    case "active_tools_changed":
                        pi.set_active_tools(["read"])
                    case "user_message_sent":
                        pi.send_user_message("Hi")
                    case "compaction_requested":
                        ctx.compact()
                done.set()

            # A thread does not know which command has started it.
            threading.Thread(target=loop.call_soon_threadsafe, args=[act]).start()
            await done.wait()

    for _ in range(2):
        server.reply(*anthropic_reply("Fine"))
    async with await opened(extension, session_file=history(tmp_path)) as session:
        await session.prompt(f"/later {kind}")
        await session.wait_for_idle()
        # What an extension does on its own is saved once the session is used.
        await session.prompt("Go")
        (entry,) = audit(session)
        assert (entry["kind"], entry["extension"]) == (kind, by(extension))


async def test_tools_stay_if_their_change_cannot_be_recorded(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.register_command("only-read")
        def only_read(args: str, ctx: ExtensionContext) -> None:
            pi.set_active_tools(["read"])

    for text in ("One", "Two"):
        server.reply(*anthropic_reply(text))
    async with await opened(extension) as session:
        await session.prompt("Hi")
        disk_is_full_for(monkeypatch, "active_tools_changed")
        with contextlib.suppress(SessionFileError):
            await session.prompt("/only-read")
        await session.prompt("Go on")
        assert "active_tools_changed" not in story(session)
    before, after = (request.body["tools"] for request in server.requests)
    assert after == before


async def test_history_tells_what_ran_instead(server: FakeServer) -> None:
    def change(pi: ExtensionAPI) -> None:
        @pi.on("tool_call")
        def other(event: Any, ctx: ExtensionContext) -> None:
            if event["input"]["command"] == "echo asked":
                event["input"]["command"] = "echo ran"

    server.reply(
        *anthropic_tools(
            ("bash", {"command": "echo asked"}), ("bash", {"command": "echo same"})
        )
    )
    server.reply(*anthropic_reply("Done"))
    async with await opened(change) as session:
        events: list[Any] = []
        session.subscribe(events.append)
        await session.prompt("Go")
        (inputs,) = [i.changed_inputs for i in session.history if i.changed_inputs]
        assert inputs == {"toolu_0": {"command": "echo ran"}}
    updates = [e for e in events if e["type"] == "tool_execution_update"]
    first = next(e for e in updates if e["toolCallId"] == "toolu_0")
    assert first["partialResult"] == {"content": []}
    assert {(e["toolCallId"], e["args"]["command"]) for e in updates} == {
        ("toolu_0", "echo ran")
    }
