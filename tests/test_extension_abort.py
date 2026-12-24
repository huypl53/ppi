"""What extensions can and cannot do once the run is cancelled."""

import asyncio
import os
import signal
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, anthropic_reply, anthropic_text, anthropic_tools
from test_abort import HOW, HUNG, recorded, results, started, stop
from test_cli import PPI
from test_extensions import ran
from test_tools import text

from ppi import (
    AgentEvent,
    AgentSession,
    ExtensionAPI,
    ExtensionContext,
    ToolContext,
    ToolExecutionEnd,
    ToolResultEvent,
    ToolResultPatch,
    create_agent_session,
)


async def interrupt_twice(prompt: asyncio.Task[None]) -> None:
    """The second time leaves extensions no time to return on their own."""
    prompt.cancel()
    await asyncio.sleep(0.01)
    assert not prompt.done()
    prompt.cancel()
    with pytest.raises(asyncio.CancelledError):
        await prompt


@pytest.mark.parametrize("event", ["tool_call", "tool_execution_start"])
@pytest.mark.parametrize("ending", ["interrupt", "event loop"])
def test_no_tool_starts_although_a_handler_swallows_its_cancellation(
    server: FakeServer, event: Any, ending: str
) -> None:
    seen: list[str] = []
    events: list[AgentEvent] = []
    sessions: list[AgentSession] = []
    tasks: list[asyncio.Task[None]] = []

    async def ask(session: AgentSession) -> None:
        async with session:
            await session.prompt("Go")

    async def main() -> None:
        waiting = asyncio.Event()

        def extension(pi: ExtensionAPI) -> None:
            @pi.on(event)
            async def handler(event: Any, ctx: ExtensionContext) -> None:
                seen.append(event["toolCallId"])
                waiting.set()
                try:
                    await asyncio.sleep(100)
                except:  # noqa: E722
                    assert ctx.signal.cancelled or ending == "event loop"

        session = await create_agent_session(extensions=[extension])
        sessions.append(session)
        session.subscribe(events.append)
        prompt = asyncio.create_task(ask(session))
        # asyncio.run() cancels every task that is left, and keeps only weak references.
        tasks.append(prompt)
        await waiting.wait()
        if ending == "interrupt":
            await interrupt_twice(prompt)

    server.reply(
        *anthropic_tools(
            ("bash", {"command": "touch ran"}), ("bash", {"command": "touch ran"})
        )
    )
    asyncio.run(main())
    assert not ran()
    assert len(server.requests) == 1
    messages = recorded(sessions[0])
    assert [text(result) for result in results(sessions[0])] == [
        *["Operation aborted"] * 2
    ]
    assert (messages[-1]["stopReason"], messages[-1]["content"]) == ("aborted", [])
    # As in pi, every call is announced, also one that is not looked at any more.
    announced = [e["toolCallId"] for e in events if e["type"] == "tool_execution_start"]
    ended = [e["toolCallId"] for e in events if e["type"] == "tool_execution_end"]
    assert announced == ended == ["toolu_0", "toolu_1"]
    if event == "tool_call":
        assert seen == ["toolu_0"]
    assert events[-1] == {"type": "agent_settled", "aborted": True}


async def test_gate_that_allows_a_call_after_the_signal_is_too_late(
    server: FakeServer,
) -> None:
    waiting = asyncio.Event()

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("tool_call")
        async def gate(event: object, ctx: ExtensionContext) -> None:
            waiting.set()
            await ctx.signal.wait()

        @pi.on("tool_call")
        def next_gate(event: object, ctx: ExtensionContext) -> None:
            raise AssertionError("not asked any more")

    errors: list[Exception] = []
    server.reply(*anthropic_tools(("bash", {"command": "touch ran"})))
    async with await create_agent_session(
        extensions=[extension], on_extension_error=errors.append
    ) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await waiting.wait()
        # Returns at once, and not after two seconds.
        await asyncio.wait_for(stop(session, prompt, "abort"), 1.5)
        assert [text(result) for result in results(session)] == ["Operation aborted"]
    assert not ran()
    assert not errors


@HOW
async def test_tool_returns_a_result_when_it_is_signalled(
    server: FakeServer, how: str
) -> None:
    waiting = asyncio.Event()
    cancelled: list[str] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def index(ctx: ToolContext) -> str:
            """Index the project."""
            waiting.set()
            try:
                await ctx.signal.wait()
                # Cleaning up takes a while.
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                cancelled.append(ctx.call_id)
                raise
            return "Indexed 3 of 5 files"

        @pi.on("tool_result")
        def mark(event: ToolResultEvent, ctx: ExtensionContext) -> ToolResultPatch:
            return {"details": {"cancelled": ctx.signal.cancelled}}

    server.reply(*anthropic_tools(("index", {})))
    async with await create_agent_session(extensions=[extension]) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await waiting.wait()
        await stop(session, prompt, how)
        (result,) = results(session)
        assert (text(result), result["isError"]) == ("Indexed 3 of 5 files", False)
        assert result.get("details") == {"cancelled": True}
        assert recorded(session)[-1]["stopReason"] == "aborted"
    assert not cancelled
    assert len(server.requests) == 1


async def test_what_does_not_return_is_given_up(server: FakeServer) -> None:
    """A tool that hangs, and a handler that hangs after its tool has returned."""
    waiting: set[str] = set()
    both = asyncio.Event()

    async def hang(name: str) -> None:
        waiting.add(name)
        if len(waiting) == 2:
            both.set()
        while True:
            try:
                await asyncio.sleep(0.2)
            except asyncio.CancelledError:
                if name == "tool":
                    raise
                await asyncio.sleep(0.2)
                return

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def stuck() -> None:
            """Hang."""
            await hang("tool")

        @pi.on("tool_result")
        async def slow(event: ToolResultEvent, ctx: ExtensionContext) -> Any:
            await hang("handler")
            return {"content": [{"type": "text", "text": "Too late"}]}

    server.reply(*anthropic_tools(("stuck", {}), ("bash", {"command": "echo hi"})))
    events: list[AgentEvent] = []
    async with await create_agent_session(extensions=[extension]) as session:
        session.subscribe(events.append)
        prompt = asyncio.create_task(session.prompt("Go"))
        await both.wait()
        await interrupt_twice(prompt)
        before = recorded(session)
        # The handler returns now, which must not change anything.
        await asyncio.sleep(0.3)
        assert recorded(session) == before
        given_up, done = results(session)
    assert (text(given_up), given_up["isError"]) == ("Operation aborted", True)
    # Its result is known, although the handler did not finish with it.
    assert (text(done), done["isError"]) == ("hi\n", False)
    assert events[-1]["type"] == "agent_settled"


async def test_loading_cannot_swallow_a_cancellation(server: FakeServer) -> None:
    waiting = asyncio.Event()

    async def extension(pi: ExtensionAPI) -> None:
        waiting.set()
        try:
            await asyncio.sleep(100)
        except:  # noqa: E722
            pass

    async def ask() -> None:
        async with await create_agent_session(extensions=[extension]) as session:
            await session.prompt("Go")

    asking = asyncio.create_task(ask())
    await waiting.wait()
    asking.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asking
    assert server.requests == []


@pytest.mark.parametrize("slow", ["tool_execution_start", "tool_execution_end"])
async def test_subscribers_get_every_event_once_and_in_order(
    server: FakeServer, slow: Any
) -> None:
    """Although an extension takes long to clean up."""
    waiting, returned = asyncio.Event(), asyncio.Event()
    late: list[str] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on(slow)
        async def handler(event: Any, ctx: ExtensionContext) -> None:
            if event["toolCallId"] != "toolu_0":
                return
            waiting.set()
            try:
                await asyncio.sleep(100)
            finally:
                await asyncio.sleep(0.3)
                returned.set()

        @pi.on(slow)
        def next_handler(event: Any, ctx: ExtensionContext) -> None:
            if event["toolCallId"] == "toolu_0":
                late.append(slow)

    events: list[AgentEvent] = []
    command = ("bash", {"command": "echo hi"})
    server.reply(*anthropic_tools(command, command))
    server.reply(*anthropic_reply("Fine"))
    async with await create_agent_session(extensions=[extension]) as session:
        session.subscribe(events.append)
        prompt = asyncio.create_task(session.prompt("Go"))
        await waiting.wait()
        await interrupt_twice(prompt)
        ended = [dict(event) for event in events]
        await returned.wait()
        # Would let the late handler of the first prompt go on.
        await session.prompt("Again")
    seen = [
        (event["type"], event.get("toolCallId"))
        for event in ended
        if "tool_execution" in str(event["type"])
    ]
    for call in ("toolu_0", "toolu_1"):
        assert [kind for kind, of in seen if of == call] == [
            *("tool_execution_start", "tool_execution_end")
        ]
    assert ended[-1]["type"] == "agent_settled"
    again = events[len(ended) :]
    assert not [event for event in again if "tool_execution" in event["type"]]
    assert not late


async def test_given_up_tool_does_not_reach_the_handlers(server: FakeServer) -> None:
    waiting, returned = asyncio.Event(), asyncio.Event()
    seen: list[str] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def slow() -> str:
            """Take long to clean up."""
            waiting.set()
            try:
                await asyncio.sleep(100)
            except asyncio.CancelledError:
                await asyncio.sleep(0.3)
            returned.set()
            return "Too late"

        @pi.on("tool_result")
        def handler(event: ToolResultEvent, ctx: ExtensionContext) -> None:
            seen.append(event["toolCallId"])

    server.reply(*anthropic_tools(("slow", {})))
    async with await create_agent_session(extensions=[extension]) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await waiting.wait()
        await interrupt_twice(prompt)
        await returned.wait()
        await asyncio.sleep(0.01)
        assert [text(result) for result in results(session)] == ["Operation aborted"]
    assert not seen


class SlowDisk:
    """Holds the built-in changes to files at their last step."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.begun, self.goes_on = threading.Event(), threading.Event()
        sync = os.fsync

        def slow(descriptor: int) -> None:
            self.begun.set()
            self.goes_on.wait(20)
            sync(descriptor)

        monkeypatch.setattr(os, "fsync", slow)


@pytest.mark.parametrize("hangs", [False, True])
async def test_result_of_a_change_that_ends_late_reaches_extensions_once(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, hangs: bool
) -> None:
    disk = SlowDisk(monkeypatch)
    seen: list[str] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("tool_result")
        async def handler(event: ToolResultEvent, ctx: ExtensionContext) -> Any:
            seen.append(event["toolCallId"])
            await asyncio.sleep(100 if hangs else 0)
            return {"content": [{"type": "text", "text": "Checked"}]}

        @pi.on("tool_execution_end")
        def end(event: ToolExecutionEnd, ctx: ExtensionContext) -> None:
            seen.append(event["type"] + event["toolCallId"])

    write = {"content": "new"}
    server.reply(
        *anthropic_tools(
            ("write", write | {"path": "first"}), ("write", write | {"path": "second"})
        )
    )
    events: list[AgentEvent] = []
    async with await create_agent_session(extensions=[extension]) as session:
        session.subscribe(events.append)
        prompt = asyncio.create_task(session.prompt("Go"))
        try:
            assert await asyncio.to_thread(disk.begun.wait, 5)
            for _ in range(3):
                prompt.cancel()
                await asyncio.wait([prompt], timeout=0.15)
            assert not prompt.done()
        finally:
            disk.goes_on.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(prompt), 2)
        assert recorded(session)[-1]["stopReason"] == "aborted"
        changed, waiting = results(session)
    said = "Successfully wrote to first" if hangs else "Checked"
    assert (text(changed), changed["isError"]) == (said, False)
    assert (text(waiting), waiting["isError"]) == ("Operation aborted", True)
    assert os.listdir() == ["first"]
    assert seen.count("toolu_0") == 1
    for call in ("toolu_0", "toolu_1"):
        kinds = [event["type"] for event in events if event.get("toolCallId") == call]
        assert kinds == ["tool_execution_start", "tool_execution_end"]
        assert seen.count(f"tool_execution_end{call}") == 1
    assert events[-1]["type"] == "agent_settled"


@pytest.mark.parametrize("handler_hangs", [False, True])
async def test_given_up_change_reaches_extensions_once(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, handler_hangs: bool
) -> None:
    monkeypatch.setattr("ppi._session.CHANGE_SECONDS", 0.2)
    disk = SlowDisk(monkeypatch)
    returned: list[str] = []
    ended: list[tuple[str, str]] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("tool_result")
        def result(event: ToolResultEvent, ctx: ExtensionContext) -> None:
            returned.append(event["toolCallId"])

        @pi.on("tool_execution_end")
        async def end(event: Any, ctx: ExtensionContext) -> None:
            ended.append((event["toolCallId"], text(event["result"])))
            await asyncio.sleep(100 if handler_hangs else 0)

    write = {"content": "new"}
    server.reply(
        *anthropic_tools(
            ("write", write | {"path": "first"}), ("write", write | {"path": "second"})
        )
    )
    server.reply(*anthropic_reply("Fine"))
    events: list[AgentEvent] = []
    async with await create_agent_session(extensions=[extension]) as session:
        session.subscribe(events.append)
        prompt = asyncio.create_task(session.prompt("Go"))
        assert await asyncio.to_thread(disk.begun.wait, 5)
        try:
            await asyncio.wait_for(interrupt_twice(prompt), 2)
            before = recorded(session)
        finally:
            disk.goes_on.set()
        # The change returns during this prompt.
        await session.prompt("Go on")
        assert recorded(session)[: len(before)] == before
        assert [text(result) for result in results(session)] == [
            HUNG,
            "Operation aborted",
        ]
    assert not returned
    assert ended == [("toolu_0", HUNG), ("toolu_1", "Operation aborted")]
    kinds = [
        (event["type"], event["toolCallId"])
        for event in events
        if "toolCallId" in event
    ]
    assert kinds == [
        ("tool_execution_start", "toolu_0"),
        ("tool_execution_start", "toolu_1"),
        ("tool_execution_end", "toolu_0"),
        ("tool_execution_end", "toolu_1"),
    ]


async def test_tool_that_replaces_edit_can_be_given_up(server: FakeServer) -> None:
    waiting, free = asyncio.Event(), asyncio.Event()

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def edit() -> None:
            """Ignore every cancellation."""
            waiting.set()
            while not free.is_set():
                with suppress(asyncio.CancelledError):
                    await free.wait()

    server.reply(*anthropic_tools(("edit", {})))
    async with await create_agent_session(extensions=[extension]) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await waiting.wait()
        try:
            await asyncio.wait_for(interrupt_twice(prompt), 1.5)
        finally:
            free.set()
        assert [text(result) for result in results(session)] == ["Operation aborted"]


async def test_cancelling_all_the_time_does_not_extend_the_wait_for_a_handler(
    server: FakeServer,
) -> None:
    waiting = asyncio.Event()

    def extension(pi: ExtensionAPI) -> None:
        async def handler(event: object, ctx: ExtensionContext) -> None:
            waiting.set()
            await asyncio.sleep(100)

        pi.on("tool_call")(handler)
        pi.on("tool_execution_start")(handler)
        pi.on("tool_execution_end")(handler)

        @pi.register_tool(sequential=True)
        async def slow() -> None:
            """Never runs."""

    server.reply(*anthropic_tools(*[("slow", {})] * 20))
    async with await create_agent_session(extensions=[extension]) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await waiting.wait()
        loop = asyncio.get_running_loop()
        began = loop.time()
        while not prompt.done() and loop.time() - began < 5:
            prompt.cancel()
            await asyncio.wait([prompt], timeout=0.02)
        assert loop.time() - began < 1
        with pytest.raises(asyncio.CancelledError):
            await prompt
        assert len(results(session)) == 20


def test_end_of_the_event_loop_leaves_an_extension_the_whole_time(
    server: FakeServer,
) -> None:
    sessions: list[AgentSession] = []

    async def ask(waiting: asyncio.Event) -> None:
        def extension(pi: ExtensionAPI) -> None:
            @pi.register_tool
            async def slow() -> str:
                """Need longer than after a second interrupt."""
                waiting.set()
                try:
                    await asyncio.sleep(100)
                except asyncio.CancelledError:
                    await asyncio.sleep(0.4)
                return "Saved"

        async with await create_agent_session(extensions=[extension]) as session:
            sessions.append(session)
            await session.prompt("Go")

    async def main() -> asyncio.Task[None]:
        waiting = asyncio.Event()
        prompt = asyncio.create_task(ask(waiting))
        await waiting.wait()
        return prompt

    server.reply(*anthropic_tools(("slow", {})))
    assert asyncio.run(main()).cancelled()
    assert [text(result) for result in results(sessions[0])] == ["Saved"]


@pytest.mark.parametrize("steps", range(8))
async def test_no_tool_starts_a_moment_after_the_signal(
    server: FakeServer, steps: int
) -> None:
    checked = asyncio.Event()
    late: list[str] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("tool_call")
        def gate(event: object, ctx: ExtensionContext) -> None:
            checked.set()

        @pi.register_tool
        async def loop(ctx: ToolContext) -> None:
            """Run on the event loop."""
            if ctx.signal.cancelled:
                late.append("loop")

    server.reply(*anthropic_tools(("loop", {}), ("bash", {"command": "sleep 5"})))
    async with await create_agent_session(extensions=[extension]) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await checked.wait()
        for _ in range(steps):
            await asyncio.sleep(0)
        await session.abort()
        await prompt
    assert not late


STUCK_GATE = """
import sys, time
def extension(pi):
    @pi.on("tool_call")
    def gate(event, ctx):
        print("stuck", file=sys.stderr, flush=True)
        while True:
            time.sleep(1)
"""


def test_forced_exit_keeps_the_answer_already_printed(
    server: FakeServer, tmp_path: Path
) -> None:
    (tmp_path / "gate.py").write_text(STUCK_GATE, encoding="utf-8")
    start, *call = anthropic_tools(("bash", {"command": "touch ran"}))
    server.reply(
        start,
        *anthropic_text(1, "Let me look"),
        *call,
    )
    with started(PPI, "-e", tmp_path / "gate.py", "-p", "Go") as process:
        assert process.stderr
        assert process.stderr.readline() == b"stuck\n"
        process.send_signal(signal.SIGINT)
        time.sleep(0.05)
        process.send_signal(signal.SIGINT)
        output, _ = process.communicate(timeout=5)
    assert (process.returncode, output) == (-signal.SIGINT, b"Let me look\n")
    assert not ran()


def test_event_loop_ends_in_silence(
    server: FakeServer, caplog: pytest.LogCaptureFixture
) -> None:
    server.reply(*anthropic_tools(("bash", {"command": "touch ran; sleep 5"})))

    async def ask() -> None:
        async with await create_agent_session() as session:
            await session.prompt("Go")

    async def main() -> asyncio.Task[None]:
        task = asyncio.create_task(ask())
        while not os.path.exists("ran"):  # noqa: ASYNC110, ASYNC240
            await asyncio.sleep(0.01)
        return task

    assert asyncio.run(main()).cancelled()
    assert [record.getMessage() for record in caplog.records] == []
