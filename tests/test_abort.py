import asyncio
import io
import os
import re
import select
import signal
import subprocess
import threading
import time
from collections.abc import Generator, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import pytest
from fake_server import (
    MESSAGE_START,
    Barrier,
    FakeServer,
    anthropic_block,
    anthropic_reply,
    anthropic_text,
    anthropic_tools,
)
from real_pi import run_pi
from test_cli import PPI
from test_sessions import read
from test_tools import LINGER, Alive, numbered, private_bytes, text

from ppi import (
    AgentEvent,
    AgentSession,
    Extension,
    ExtensionAPI,
    SessionClosedError,
    ToolResultMessage,
    create_agent_session,
)

NO_USAGE = {
    **{"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 0},
    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0},
}


def recorded(session: AgentSession) -> list[dict[str, object]]:
    """The messages after the system message, which must be the same on disk."""
    messages = [dict(message) for message in session.messages[1:]]
    assert session.session_file
    entries = read(session.session_file)[4:]
    assert [entry["message"] for entry in entries] == messages
    return messages


async def stop(session: AgentSession, prompt: asyncio.Task[None], how: str) -> None:
    """End the prompt in one of the ways that all have to leave the same session."""
    if how == "abort":
        await session.abort()
        await prompt
    elif how == "close":
        await session.close()
        with pytest.raises(SessionClosedError):
            await prompt
    else:
        prompt.cancel()
        with pytest.raises(asyncio.CancelledError):
            await prompt


HOW = pytest.mark.parametrize("how", ["abort", "close", "cancel"])


@HOW
async def test_answer_so_far_is_recorded_as_aborted(
    server: FakeServer, how: str
) -> None:
    barrier = Barrier()
    call = anthropic_block(
        1,
        {"type": "tool_use", "id": "toolu_0", "name": "bash", "input": {}},
        {"type": "input_json_delta", "partial_json": '{"command": "touch ran'},
    )
    # In one piece, so that the start of the call has arrived when the text has.
    parts = [MESSAGE_START, *anthropic_text(0, "Let me"), *call[:-1]]
    server.reply("".join(str(part) for part in parts), barrier)
    events: list[AgentEvent] = []
    arrived = asyncio.Event()

    def listener(event: AgentEvent) -> None:
        events.append(event)
        if event["type"] == "message_update":
            arrived.set()

    async with await create_agent_session() as session:
        session.subscribe(listener)
        prompt = asyncio.create_task(session.prompt("Hi"))
        await asyncio.wait_for(arrived.wait(), 5)
        await stop(session, prompt, how)
        barrier.release()
        assert await asyncio.to_thread(server.disconnected.wait, 5)
        _, answer = recorded(session)
    assert answer["stopReason"] == "aborted"
    assert answer["errorMessage"] == "This operation was aborted"
    said, called = session.messages[-1]["content"]
    assert said == {"type": "text", "text": "Let me"}
    assert isinstance(called, dict)
    assert (called["type"], called.get("arguments")) == ("toolCall", {})
    assert '{"command": "touch ran' in str(called.get("argumentsError"))
    assert answer["usage"] != NO_USAGE
    assert [event["type"] for event in events[-4:]] == [
        *("message_end", "turn_end", "agent_end", "agent_settled")
    ]
    assert events[-1] == {"type": "agent_settled", "aborted": True}


@HOW
async def test_prompt_stopped_before_its_request_is_recorded(
    server: FakeServer, how: str
) -> None:
    async with await create_agent_session() as session:
        prompt = asyncio.create_task(session.prompt("Hi"))
        # Now the prompt has begun, and the run it started has not.
        await asyncio.sleep(0)
        await stop(session, prompt, how)
        user, answer = recorded(session)
    assert user["content"] == [{"type": "text", "text": "Hi"}]
    assert (answer["stopReason"], answer["content"]) == ("aborted", [])
    assert answer["usage"] == NO_USAGE
    assert server.requests == []


async def test_next_prompt_leaves_the_aborted_answer_out(server: FakeServer) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    server.reply(*anthropic_reply("Fine"))
    async with await create_agent_session() as session:
        await session.abort()
        prompt = asyncio.create_task(session.prompt("Hi"))
        await asyncio.to_thread(barrier.reached.wait, 5)
        # The session is free as soon as abort() returns, and may be told twice.
        await asyncio.gather(session.abort(), session.abort())
        await session.prompt("Again")
        await prompt
        await session.abort()
        assert session.last_assistant_text == "Fine"
    roles = [message["role"] for message in server.requests[1].body["messages"]]
    assert roles == ["user", "user"]


class Tools:
    """Follows which calls of a prompt have ended."""

    def __init__(self, session: AgentSession, *wanted: str) -> None:
        self.ended: list[str] = []
        self.wanted = asyncio.Event()
        self._wanted = set(wanted)
        session.subscribe(self._listen)

    def _listen(self, event: AgentEvent) -> None:
        if event["type"] == "tool_execution_end":
            self.ended.append(event["toolCallId"])
            if self._wanted <= set(self.ended):
                self.wanted.set()


def results(session: AgentSession) -> list[ToolResultMessage]:
    return [m for m in session.messages if m["role"] == "toolResult"]


@HOW
async def test_batch_cut_short_keeps_what_had_finished(
    server: FakeServer, tmp_path: Path, how: str
) -> None:
    alive = Alive(tmp_path / "project")
    server.reply(
        *anthropic_tools(
            ("bash", {"command": "echo hi"}),
            ("bash", {"command": f"seq 5000; {LINGER}wait"}),
            ("read", {"path": "gone.txt"}),
            ("bash", {"command": "sleep 100"}),
        )
    )
    try:
        async with await create_agent_session() as session:
            tools = Tools(session, "toolu_0", "toolu_2")
            prompt = asyncio.create_task(session.prompt("Go"))
            await asyncio.wait_for(tools.wanted.wait(), 5)
            await asyncio.to_thread(alive.wait_until_up)
            await stop(session, prompt, how)
            await asyncio.to_thread(alive.wait_until_gone)
            messages = recorded(session)
            done, long, gone, silent = results(session)
    finally:
        alive.kill()
    assert (text(done), done["isError"]) == ("hi\n", False)
    assert "No such file" in text(gone)
    assert (text(silent), silent["isError"]) == ("Command aborted", True)
    match = re.fullmatch(
        re.escape(numbered(3001, 5000))
        + r"\n\n\[Showing lines 3001-5000 of 5000. Full output: (.+)\]"
        r"\n\nCommand aborted",
        text(long),
    )
    assert match
    assert long["isError"]
    assert private_bytes(Path(match[1])).decode() == numbered(1, 5000) + "\n"
    assert all("durationMs" in result for result in results(session))
    assert sorted(tools.ended) == [f"toolu_{index}" for index in range(4)]
    # As in pi, the empty answer after the results says that the run was aborted.
    assert [message["role"] for message in messages] == [
        *("user", "assistant", *["toolResult"] * 4, "assistant")
    ]
    assert (messages[1]["stopReason"], messages[-1]["stopReason"]) == (
        *("toolUse", "aborted"),
    )
    assert messages[-1]["content"] == []
    assert len(server.requests) == 1


class HungDrive:
    """Stands in for a network drive that does not answer while `stuck` is opened."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, project: Path) -> None:
        self.reached = threading.Event()
        self.answer = threading.Event()
        (project / "stuck").write_text("Too late", encoding="utf-8")
        opens = Path.open

        def slow(path: Path, mode: str = "r", **options: Any) -> object:
            if path.name != "stuck":
                return opens(path, mode, **options)
            self.reached.set()
            self.answer.wait(20)
            return io.BytesIO(b"Too late")

        monkeypatch.setattr(Path, "open", slow)


@pytest.fixture
def drive(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[HungDrive]:
    drive = HungDrive(monkeypatch, tmp_path / "project")
    yield drive
    drive.answer.set()


class HungDisk:
    """Does not finish a change until it is told to answer."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.reached = threading.Event()
        self.answer = threading.Event()
        sync = os.fsync

        def slow(descriptor: int) -> None:
            self.reached.set()
            self.answer.wait(20)
            sync(descriptor)

        monkeypatch.setattr(os, "fsync", slow)


@pytest.fixture
def disk(monkeypatch: pytest.MonkeyPatch) -> Iterator[HungDisk]:
    disk = HungDisk(monkeypatch)
    yield disk
    disk.answer.set()


HUNG = (
    "The change had begun, but did not finish in time after the abort. It may still "
    "take effect: read the file before you go on."
)
HUNG_CALLS = [
    ("bash", {"command": "echo done"}),
    ("write", {"path": "first", "content": "new"}),
    ("write", {"path": "second", "content": "new"}),
]


@pytest.mark.parametrize("how", ["abort", "close", "cancel", "cancel all the time"])
async def test_change_that_hangs_is_given_up(
    server: FakeServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disk: HungDisk,
    how: str,
) -> None:
    monkeypatch.setattr("ppi._session.GRACE_SECONDS", 0.2)
    monkeypatch.setattr("ppi._session.CHANGE_SECONDS", 0.2, raising=False)
    server.reply(*anthropic_tools(*HUNG_CALLS))
    server.reply(*anthropic_reply("Fine"))
    async with await create_agent_session() as session:
        tools = Tools(session, "toolu_0")
        prompt = asyncio.create_task(session.prompt("Go"))
        await asyncio.wait_for(tools.wanted.wait(), 5)
        assert await asyncio.to_thread(disk.reached.wait, 5)
        # So that a failure does not take the 20 seconds.
        rescue = threading.Timer(3, disk.answer.set)
        rescue.start()
        while how == "cancel all the time" and not prompt.done():
            prompt.cancel()
            await asyncio.wait([prompt], timeout=0.02)
        await stop(session, prompt, how)
        rescue.cancel()
        assert not disk.answer.is_set()
        before = recorded(session)
        shown = [(text(result), result["isError"]) for result in results(session)]
        assert shown == [("done\n", False), (HUNG, True), ("Operation aborted", True)]

        disk.answer.set()
        if how != "close":
            await session.prompt("Go on")
            assert recorded(session)[: len(before)] == before
            assert sorted(tools.ended) == ["toolu_0", "toolu_1", "toolu_2"]
    assert not (tmp_path / "project" / "second").exists()


def hanging_extension(pi: ExtensionAPI) -> None:
    @pi.on("tool_execution_end")
    async def handler(event: object, ctx: object) -> None:
        await asyncio.sleep(100)


@pytest.mark.parametrize("extensions", [[], [hanging_extension]])
def test_event_loop_ends_although_a_change_hangs(
    server: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
    disk: HungDisk,
    extensions: list[Extension],
) -> None:
    monkeypatch.setattr("ppi._session.GRACE_SECONDS", 0.2)
    monkeypatch.setattr("ppi._session.CHANGE_SECONDS", 0.2, raising=False)
    server.reply(*anthropic_tools(*HUNG_CALLS))
    sessions: list[AgentSession] = []

    async def ask() -> None:
        async with await create_agent_session(extensions=extensions) as session:
            sessions.append(session)
            await session.prompt("Go")

    async def main() -> asyncio.Task[None]:
        prompt = asyncio.create_task(ask())
        assert await asyncio.to_thread(disk.reached.wait, 5)
        return prompt

    rescue = threading.Timer(3, disk.answer.set)
    rescue.start()
    assert asyncio.run(main()).cancelled()
    rescue.cancel()
    assert not disk.answer.is_set()
    assert text(results(sessions[0])[1]) == HUNG


async def test_change_that_has_begun_finishes_although_tools_are_given_up(
    server: FakeServer, tmp_path: Path, disk: HungDisk
) -> None:
    first, second = (tmp_path / "project" / name for name in ("first", "second"))
    server.reply(
        *anthropic_tools(
            ("write", {"path": "first", "content": "new"}),
            ("write", {"path": "second", "content": "new"}),
        )
    )
    async with await create_agent_session() as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        try:
            assert await asyncio.to_thread(disk.reached.wait, 5)
            for _ in range(3):
                prompt.cancel()
                # Longer than the tools get after the second time.
                await asyncio.wait([prompt], timeout=0.2)
            assert not prompt.done()
        finally:
            disk.answer.set()
        with pytest.raises(asyncio.CancelledError):
            await prompt
        recorded(session)
        changed, waiting = results(session)
    assert first.read_text("utf-8") == "new"
    assert (text(changed), changed["isError"]) == ("Successfully wrote to first", False)
    assert (text(waiting), waiting["isError"]) == ("Operation aborted", True)
    assert not second.exists()


async def test_tool_that_does_not_return_is_given_up(
    server: FakeServer, drive: HungDrive
) -> None:
    server.reply(
        *anthropic_tools(
            ("read", {"path": "stuck"}), ("bash", {"command": "echo hi; sleep 100"})
        )
    )
    server.reply(*anthropic_reply("Fine"))
    async with await create_agent_session() as session:
        tools = Tools(session, "toolu_1")
        prompt = asyncio.create_task(session.prompt("Go"))
        await asyncio.to_thread(drive.reached.wait, 5)
        prompt.cancel()
        await asyncio.wait_for(tools.wanted.wait(), 5)
        assert not prompt.done()
        # The second time cuts the wait short. The full wait is tested with the command.
        prompt.cancel()
        with pytest.raises(asyncio.CancelledError):
            await prompt
        before = recorded(session)
        stuck, silent = results(session)
        assert (text(stuck), stuck["isError"]) == ("Operation aborted", True)
        assert stuck.get("durationMs", 0) >= 100
        assert "Command aborted" in text(silent)

        # Now it does return, while the next prompt runs.
        drive.answer.set()
        await session.prompt("Go on")
        assert recorded(session)[: len(before)] == before
        assert sorted(tools.ended) == ["toolu_0", "toolu_1"]
    sent = server.requests[1].body["messages"]
    assert [block["content"] for block in sent[2]["content"]] == [
        *(text(stuck), text(silent))
    ]


async def test_cancelling_all_the_time_does_not_extend_the_wait(
    server: FakeServer, drive: HungDrive
) -> None:
    server.reply(*anthropic_tools(("read", {"path": "stuck"})))
    async with await create_agent_session() as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await asyncio.to_thread(drive.reached.wait, 5)
        began = time.monotonic()
        while not prompt.done() and time.monotonic() - began < 5:
            prompt.cancel()
            await asyncio.wait([prompt], timeout=0.02)
        drive.answer.set()
        assert time.monotonic() - began < 1
        with pytest.raises(asyncio.CancelledError):
            await prompt
        assert [text(result) for result in results(session)] == ["Operation aborted"]


@pytest.mark.parametrize("failing", ["tool_execution_end", "message_start"])
async def test_failing_subscriber_does_not_lose_results(
    server: FakeServer, failing: str
) -> None:
    server.reply(
        *anthropic_tools(("bash", {"command": "echo hi"}), ("read", {"path": "gone"}))
    )
    async with await create_agent_session() as session:

        def listener(event: AgentEvent) -> None:
            if event["type"] == failing and len(session.messages) > 2:
                raise ZeroDivisionError

        session.subscribe(listener)
        with pytest.raises(ZeroDivisionError):
            await session.prompt("Go")
        recorded(session)
        first, second = results(session)
        assert text(first) in ("hi\n", "Command aborted", "hi\n\n\nCommand aborted")
        assert "No such file" in text(second)


def test_end_of_the_event_loop_leaves_the_same_session(
    server: FakeServer, tmp_path: Path
) -> None:
    """asyncio.run() cancels every task at once, also the ones inside the session."""
    alive = Alive(tmp_path / "project")
    server.reply(
        *anthropic_tools(
            ("bash", {"command": "echo hi"}),
            ("bash", {"command": f"echo half; {LINGER}wait"}),
            ("read", {"path": "gone.txt"}),
        )
    )
    sessions: list[AgentSession] = []

    async def ask(session: AgentSession) -> None:
        async with session:
            await session.prompt("Go")

    async def main() -> asyncio.Task[None]:
        session = await create_agent_session()
        sessions.append(session)
        tools = Tools(session, "toolu_0", "toolu_2")
        prompt = asyncio.create_task(ask(session))
        await asyncio.wait_for(tools.wanted.wait(), 5)
        await asyncio.to_thread(alive.wait_until_up)
        return prompt

    try:
        assert asyncio.run(main()).cancelled()
        alive.wait_until_gone()
    finally:
        alive.kill()
    messages = recorded(sessions[0])
    assert [text(result) for result in results(sessions[0])][:2] == [
        *("hi\n", "half\n\n\nCommand aborted")
    ]
    assert messages[-1]["stopReason"] == "aborted"


def test_end_of_the_event_loop_leaves_tools_the_whole_time(
    server: FakeServer, tmp_path: Path
) -> None:
    # In a process group of its own, the background process is not killed, and holds the
    # output. So the tool needs longer to return than after a second interrupt.
    command = "set -m; sleep 100 & echo $! > pid; echo half; mkdir up; wait"
    server.reply(*anthropic_tools(("bash", {"command": command})))
    sessions: list[AgentSession] = []

    async def ask() -> None:
        async with await create_agent_session() as session:
            sessions.append(session)
            await session.prompt("Go")

    async def main() -> asyncio.Task[None]:
        prompt = asyncio.create_task(ask())
        while not (tmp_path / "project" / "up").exists():  # noqa: ASYNC110, ASYNC240
            await asyncio.sleep(0.01)
        return prompt

    try:
        assert asyncio.run(main()).cancelled()
    finally:
        os.kill(int((tmp_path / "project" / "pid").read_text("utf-8")), signal.SIGKILL)
    (result,) = results(sessions[0])
    assert text(result) == "half\n\n\nCommand aborted"


@pytest.mark.parametrize("steps", range(4))
def test_end_of_the_event_loop_leaves_no_process_that_just_started(
    server: FakeServer, tmp_path: Path, steps: int
) -> None:
    server.reply(*anthropic_tools(*[("bash", {"command": f"{LINGER}wait"})] * 3))
    # Every process of the commands inherits it, so its end proves that all are gone.
    read_end, write_end = os.pipe()
    os.set_inheritable(write_end, True)
    groups: list[int] = []
    popen = subprocess.Popen

    class Inheriting(popen[bytes]):
        def __init__(self, command: list[str], **options: Any) -> None:
            super().__init__(command, **options, pass_fds=[write_end])
            groups.append(self.pid)

    async def ask() -> None:
        async with await create_agent_session() as session:
            session.subscribe(listener)
            await session.prompt("Go")

    begun = asyncio.Event()

    def listener(event: AgentEvent) -> None:
        if event["type"] == "tool_execution_start" and event["toolCallId"] == "toolu_2":
            begun.set()

    async def main() -> asyncio.Task[None]:
        prompt = asyncio.create_task(ask())
        await begun.wait()
        for _ in range(steps):
            await asyncio.sleep(0)
        return prompt

    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(subprocess, "Popen", Inheriting)
            assert asyncio.run(main()).cancelled()
        os.close(write_end)
        assert select.select([read_end], [], [], 3)[0], "a process is still running"
    finally:
        for group in groups:
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGKILL)
        os.close(read_end)


@contextmanager
def started(
    *command: str | Path, stdin: int | None = None
) -> Generator[subprocess.Popen[bytes]]:
    # Tests started in the background ignore SIGINT, and the command would inherit that.
    previous = signal.signal(signal.SIGINT, signal.SIG_DFL)
    try:
        process = subprocess.Popen(
            command, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
    finally:
        signal.signal(signal.SIGINT, previous)
    with process:
        try:
            yield process
        finally:
            process.kill()


SIGNALS = pytest.mark.parametrize(
    # As in pi, Ctrl-C ends the command as the signal itself would, so that a shell
    # script that runs it stops too.
    ("number", "status"),
    [(signal.SIGINT, -signal.SIGINT), (signal.SIGTERM, 143), (signal.SIGHUP, 129)],
)


@SIGNALS
def test_signal_during_an_answer_records_it(
    server: FakeServer, tmp_path: Path, number: signal.Signals, status: int
) -> None:
    server.reply(*anthropic_reply("Hel", Barrier(), "lo"))
    with started(PPI, "-p", "Hi") as process:
        assert process.stdout
        assert os.read(process.stdout.fileno(), 100) == b"Hel"
        process.send_signal(number)
        output, errors = process.communicate(timeout=10)
    assert (process.returncode, output, errors) == (status, b"\n", b"")
    (path,) = (tmp_path / "home").rglob("*.jsonl")
    answer = read(path)[-1]["message"]
    assert (answer["role"], answer["stopReason"]) == ("assistant", "aborted")
    assert answer["content"] == [{"type": "text", "text": "Hel"}]


STUCK = """
import signal, sys, threading
from pathlib import Path
from ppi.cli import main

opens = Path.open

def stuck(path, *args, **options):
    if path.name == "stuck":
        # The system may hand a signal to any thread. Here it is always this one, so the
        # main thread is not interrupted while it waits.
        signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGTERM])
        print("stuck", file=sys.stderr, flush=True)
        threading.Event().wait()
    return opens(path, *args, **options)

Path.open = stuck
signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGTERM])
sys.argv = ["ppi", "-p", "Go"]
sys.exit(main())
"""


def test_command_ends_although_a_tool_does_not(
    server: FakeServer, tmp_path: Path
) -> None:
    """After a short time on its own, and at once if it is asked again."""
    (tmp_path / "project" / "stuck").touch()
    calls = [("read", {}), ("read", {"path": "stuck"})]
    python = PPI.with_name("python")
    server.reply(*anthropic_tools(*calls))
    server.reply(*anthropic_tools(*calls))
    with (
        started(python, "-c", STUCK) as patient,
        started(python, "-c", STUCK) as impatient,
    ):
        for process in (patient, impatient):
            assert process.stderr
            assert process.stderr.readline() == b"stuck\n"
        patient.send_signal(signal.SIGTERM)
        began = time.monotonic()
        impatient.send_signal(signal.SIGINT)
        time.sleep(0.05)
        impatient.send_signal(signal.SIGINT)
        assert impatient.communicate(timeout=10) == (b"", b"")
        assert time.monotonic() - began < 1.5
        assert patient.communicate(timeout=10) == (b"", b"")
        assert 1.5 < time.monotonic() - began < 5
    assert (patient.returncode, impatient.returncode) == (143, -signal.SIGINT)
    for path in (tmp_path / "home").rglob("*.jsonl"):
        done, given_up, answer = [entry["message"] for entry in read(path)[-3:]]
        assert "'path' is a required property" in done["content"][0]["text"]
        assert given_up["content"][0]["text"] == "Operation aborted"
        assert answer["stopReason"] == "aborted"


HUNG_DISK = """
import os, sys, threading
from ppi import _session
from ppi.cli import main

def stuck(descriptor):
    print("stuck", file=sys.stderr)
    threading.Event().wait()

os.fsync = stuck
_session.CHANGE_SECONDS = 0.3
sys.argv = ["ppi", "-p", "Go"]
sys.exit(main())
"""


def test_command_ends_although_a_change_hangs(
    server: FakeServer, tmp_path: Path
) -> None:
    signals = [[signal.SIGINT], [signal.SIGINT] * 2, [signal.SIGTERM]]
    # There already, because only one process could create it.
    (tmp_path / "project" / "first").touch()
    for _ in signals:
        # The first call is over before the others start.
        server.reply(*anthropic_tools(("read", {}), *HUNG_CALLS[1:]))
    python = PPI.with_name("python")
    with (
        started(python, "-c", HUNG_DISK) as one,
        started(python, "-c", HUNG_DISK) as two,
        started(python, "-c", HUNG_DISK) as term,
    ):
        processes = (one, two, term)
        for process in processes:
            assert process.stderr
            assert process.stderr.readline() == b"stuck\n"
        for process, numbers in zip(processes, signals, strict=True):
            for number in numbers:
                process.send_signal(number)
                time.sleep(0.05)
        for process in processes:
            assert process.communicate(timeout=6) == (b"", b"")
    assert [process.returncode for process in processes] == [-2, -2, 143]
    paths = list((tmp_path / "home").rglob("*.jsonl"))
    assert len(paths) == 3
    for path in paths:
        done, hung, waiting, answer = [e["message"] for e in read(path)[-4:]]
        assert "'path' is a required property" in done["content"][0]["text"]
        assert hung["content"][0]["text"] == HUNG
        assert waiting["content"][0]["text"] == "Operation aborted"
        assert answer["stopReason"] == "aborted"


@pytest.mark.parametrize("how", ["together", "held"])
def test_many_signals_do_not_lose_results(
    server: FakeServer, tmp_path: Path, how: str
) -> None:
    (tmp_path / "project" / "stuck").touch()
    server.reply(*anthropic_tools(("read", {}), ("read", {"path": "stuck"})))
    with started(PPI.with_name("python"), "-c", STUCK) as process:
        assert process.stderr
        assert process.stderr.readline() == b"stuck\n"
        began = time.monotonic()
        if how == "together":
            # So that the event loop finds both when it goes on.
            process.send_signal(signal.SIGSTOP)
            process.send_signal(signal.SIGHUP)
            process.send_signal(signal.SIGINT)
            process.send_signal(signal.SIGCONT)
        else:
            while process.poll() is None and time.monotonic() - began < 5:
                process.send_signal(signal.SIGINT)
                time.sleep(0.02)
        assert process.communicate(timeout=10) == (b"", b"")
        # The second one cuts the two seconds short.
        assert time.monotonic() - began < 1.5
    assert process.returncode in ((129, -2) if how == "together" else (-2,))
    (path,) = (tmp_path / "home").rglob("*.jsonl")
    done, given_up, answer = [entry["message"] for entry in read(path)[-3:]]
    assert "'path' is a required property" in done["content"][0]["text"]
    assert given_up["content"][0]["text"] == "Operation aborted"
    assert answer["stopReason"] == "aborted"


def test_second_interrupt_ends_a_command_that_nobody_reads(server: FakeServer) -> None:
    server.reply(*anthropic_reply("x" * 1_000_000))
    with started(PPI, "-p", "Hi") as process:
        assert process.stdout
        # Full from now on, so the command waits in the middle of its output.
        os.read(process.stdout.fileno(), 1)
        process.send_signal(signal.SIGINT)
        time.sleep(0.05)
        process.send_signal(signal.SIGINT)
        assert process.wait(5) == -signal.SIGINT


async def test_aborted_session_goes_on_in_ppi_and_in_pi(
    server: FakeServer, tmp_path: Path, pi: tuple[Path, Path]
) -> None:
    server.reply(
        *anthropic_tools(
            ("bash", {"command": "echo hi"}),
            ("bash", {"command": "echo half; sleep 100"}),
        )
    )
    barrier = Barrier()
    server.reply(*anthropic_reply("Never", barrier, " finished"))
    server.reply(*anthropic_reply("Fine"))
    async with await create_agent_session() as session:
        tools = Tools(session, "toolu_0")
        prompt = asyncio.create_task(session.prompt("Go"))
        await asyncio.wait_for(tools.wanted.wait(), 5)
        await session.abort()
        await prompt
        prompt = asyncio.create_task(session.prompt("Go on"))
        await asyncio.to_thread(barrier.reached.wait, 5)
        await session.abort()
        await prompt
        await session.prompt("Again")
    assert session.session_file
    original = session.session_file.read_bytes()
    copy = pi[1] / "copy.jsonl"
    copy.write_bytes(original)
    server.reply(*anthropic_reply("Welcome"))
    args = ("--session", str(copy), "-p", "More")
    project = tmp_path / "project"
    output = await asyncio.to_thread(run_pi, *pi, project, server, *args)
    assert output == "Welcome\n"
    assert copy.read_bytes().startswith(original)

    def sent(body: dict[str, Any]) -> list[object]:
        blocks = [
            block
            for message in body["messages"]
            if message["role"] != "system"
            for block in message["content"]
        ]
        return [
            block.get("text") or block.get("content") or block["id"] for block in blocks
        ]

    aborted = text(results(session)[1])
    assert aborted in ("Command aborted", "half\n\n\nCommand aborted")
    ours = [
        *("Go", "toolu_0", "toolu_1", "hi\n", aborted),
        *("Go on", "Again"),
    ]
    assert sent(server.requests[2].body) == ours
    assert sent(server.requests[3].body) == [*ours, "Fine", "More"]
