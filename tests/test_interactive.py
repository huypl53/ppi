"""The conversation in a terminal, driven through a pseudo-terminal."""

import fcntl
import os
import pty
import re
import select
import signal
import struct
import subprocess
import sys
import termios
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import pyte
import pytest
from fake_server import (
    MESSAGE_START,
    Barrier,
    FakeServer,
    anthropic_reply,
    anthropic_text,
    anthropic_tools,
)
from test_cli import PPI, run
from test_sessions import read
from test_tools import LINGER, Alive

CTRL_C, CTRL_D, UP = "\x03", "\x04", "\x1b[A"

# Stands in for the shell. The terminal has to control it, so that closing it sends
# SIGHUP, and macOS takes the terminal away once the process that it controls has ended.
SHELL = """
import fcntl, signal, subprocess, sys, termios
fcntl.ioctl(0, termios.TIOCSCTTY, 0)
for number in (signal.SIGINT, signal.SIGHUP):
    signal.signal(number, lambda *_: None)


def modes():
    found = termios.tcgetattr(0)
    # MacOS sets this one itself, until the next read.
    found[3] &= ~termios.PENDIN
    return found


before = modes()
report = open(int(sys.argv[1]), "w", buffering=1)
process = subprocess.Popen(sys.argv[2:])
print(process.pid, file=report)
status = process.wait()
try:
    is_restored = modes() == before
except termios.error:
    is_restored = False
print(status, int(is_restored), file=report)
sys.stdin.read()
"""


class Window:
    """A terminal with `ppi` in it, and what it shows."""

    def __init__(self, *command: str | Path, columns: int = 100) -> None:
        self._end, self.tty = pty.openpty()
        self.raw = b""
        self._screen = pyte.Screen(columns, 40)
        self._stream = pyte.ByteStream(self._screen)
        self.resize(columns)
        reports, report = os.pipe()
        self._shell = subprocess.Popen(
            [sys.executable, "-c", SHELL, str(report), *command],
            stdin=self.tty,
            stdout=self.tty,
            stderr=self.tty,
            start_new_session=True,
            pass_fds=[report],
            # Pyte does not wrap lines again when it becomes narrower, just as xterm.
            env=os.environ | {"TERM": "xterm-256color", "XTERM_VERSION": "1"},
        )
        os.close(report)
        self._reports = open(reports, encoding="utf-8")  # noqa: SIM115
        self.pid = int(self._reports.readline())
        self._restored = False

    def resize(self, columns: int) -> None:
        self._screen.resize(40, columns)
        fcntl.ioctl(self.tty, termios.TIOCSWINSZ, struct.pack("4H", 40, columns, 0, 0))

    def type(self, text: str) -> None:
        os.write(self._end, text.encode())

    def send(self, text: str) -> None:
        self.type(text + "\r")

    @property
    def text(self) -> str:
        return "\n".join(line.rstrip() for line in self._screen.display).rstrip()

    def wait(self, wanted: str | Callable[[str], bool], seconds: float = 10) -> str:
        """Read until the screen shows it."""
        is_there = (lambda text: wanted in text) if isinstance(wanted, str) else wanted
        limit = time.monotonic() + seconds
        while not (self._is_drawn() and is_there(self.text)):
            left = limit - time.monotonic()
            if left <= 0 or not self._read(left):
                raise AssertionError(f"{wanted!r} did not appear:\n{self.text}")
        return self.text

    def _is_drawn(self) -> bool:
        """The status line comes last, after what moved up above the prompt."""
        begun = b"\x1b[?2004h" in self.raw
        return not begun or "anthropic" in self.text.rpartition("\n")[2]

    def wait_until_idle(self) -> str:
        return self.wait(lambda text: "Ctrl-C to" not in text)

    def leave(self) -> int:
        """Read until the process has ended, and return its status."""
        limit = time.monotonic() + 10
        while not select.select([self._reports], [], [], 0)[0]:
            assert time.monotonic() < limit, f"still running:\n{self.text}"
            if self._end == -1:
                time.sleep(0.01)
            else:
                self._read(0.05)
        while self._end != -1 and self._read(0):
            pass
        status, restored = map(int, self._reports.readline().split())
        self._restored = bool(restored)
        return status

    def _read(self, seconds: float) -> bool:
        if not select.select([self._end], [], [], seconds)[0]:
            return False
        try:
            data = os.read(self._end, 1 << 16)
        except OSError:
            # How Linux tells the end.
            data = b""
        self.raw += data
        self._stream.feed(data)
        return bool(data)

    def is_as_before(self) -> bool:
        """Whether the shell gets back a terminal that works."""
        return (
            self._restored
            and not self._screen.cursor.hidden
            and self.raw.rfind(b"\x1b[?2004l") >= self.raw.rfind(b"\x1b[?2004h")
        )

    def hang_up(self) -> None:
        os.close(self.tty)
        os.close(self._end)
        self.tty = self._end = -1

    def close(self) -> None:
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(self._shell.pid, signal.SIGKILL)
        for descriptor in (self._end, self.tty):
            if descriptor != -1:
                os.close(descriptor)
        # Only now, because macOS keeps it until somebody reads its last output.
        self._shell.wait()
        self._reports.close()


@contextmanager
def opened(*args: str | Path, columns: int = 100) -> Generator[Window]:
    with started(PPI, *args, columns=columns) as window:
        window.wait("/help lists the commands")
        window.wait("anthropic/claude-opus-5-6")
        yield window


@contextmanager
def started(*command: str | Path, columns: int = 100) -> Generator[Window]:
    window = Window(*command, columns=columns)
    try:
        yield window
    finally:
        window.close()


def messages(tmp_path: Path) -> list[dict[str, Any]]:
    (path,) = (tmp_path / "home").rglob("*.jsonl")
    entries = [entry for entry in read(path) if entry["type"] == "message"]
    return [entry["message"] for entry in entries[1:]]


def asked(server: FakeServer) -> list[str]:
    """What the user said last in each request."""
    return [
        request.body["messages"][-1]["content"][-1]["text"]
        for request in server.requests
    ]


def test_talk_and_leave(server: FakeServer, tmp_path: Path) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply("One\nTw", barrier, "o"))
    server.reply(*anthropic_reply("Three"))
    with opened() as window:
        window.send("Hi")
        shown = window.wait("Tw")
        assert "\n> Hi\n\nOne\nTw\n\n>\nWorking" in shown
        barrier.release()
        shown = window.wait_until_idle()
        assert "One\nTwo\n\n>\nanthropic/claude-opus-5-6 · 45 tokens · $0.0004" in shown
        # Up gets the last message back, and the cursor is at its end.
        window.type(UP)
        window.wait(lambda text: text.count("> Hi") == 2)
        window.send(" again")
        window.wait("Three")
        window.wait_until_idle()
        window.send("/quit")
        assert window.leave() == 0
        assert window.is_as_before()
        assert window.text.endswith("Three")
    assert asked(server) == ["Hi", "Hi again"]
    roles = [message["role"] for message in messages(tmp_path)]
    assert roles == ["user", "assistant", "user", "assistant"]


def test_commands_are_completed_and_listed(server: FakeServer) -> None:
    with opened() as window:
        window.type("/")
        window.wait(lambda text: "/help" in text and "Leave" in text)
        window.type("he\t")
        window.wait("> /help")
        window.type("\r")
        shown = window.wait("Ctrl-D")
        assert re.search(r"^/help +Show the commands", shown, re.MULTILINE)
        assert re.search(r"^/quit +Leave$", shown, re.MULTILINE)
        # As in pi, the start of a name is enough.
        window.send("/q")
        assert window.leave() == 0
    assert server.requests == []


def test_what_is_no_command_goes_to_the_model(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.send("/usr/bin is a directory")
        window.wait("Fine")
    assert asked(server) == ["/usr/bin is a directory"]


def test_tools_are_shown_with_their_outcome(server: FakeServer) -> None:
    command = "seq 8; until [ -e go ]; do sleep 0.01; done"
    server.reply(
        *anthropic_tools(
            ("bash", {"command": command}), ("read", {"path": "gone", "limit": 5})
        )
    )
    server.reply(*anthropic_reply("Done"))
    with opened() as window:
        window.send("Go")
        window.wait("✗ read gone limit=5")
        shown = window.wait(lambda text: "… read" not in text)
        assert "No such file" in shown
        assert f"… bash {command}\n\n>\nWorking" in shown
        Path("go").touch()
        shown = window.wait("Done")
        assert f"✓ bash {command}\n  (3 more lines above)\n  4\n  5\n" in shown


def test_ctrl_c_interrupts_and_stays(server: FakeServer, tmp_path: Path) -> None:
    alive = Alive(tmp_path / "project")
    server.reply(*anthropic_tools(("bash", {"command": f"{LINGER}wait"})))
    server.reply(*anthropic_reply("Hel", Barrier(), "lo"))
    server.reply(*anthropic_reply("Fine"))
    try:
        with opened() as window:
            window.send("Go")
            alive.wait_until_up()
            window.wait("Working")
            # What is typed during a run stays when it is interrupted.
            window.type("Next" + CTRL_C)
            shown = window.wait_until_idle()
            assert "Command aborted\n\nInterrupted.\n\n> Next\n" in shown
            alive.wait_until_gone()
            window.type("\r")
            window.wait("Hel")
            window.type(CTRL_C)
            window.wait(lambda text: text.count("Interrupted.") == 2)
            window.wait_until_idle()
            window.send("Again")
            window.wait("Fine")
            window.wait_until_idle()
            window.type(CTRL_D)
            assert window.leave() == 0
    finally:
        alive.kill()
    assert asked(server)[1:] == ["Next", "Again"]
    reasons = [m["stopReason"] for m in messages(tmp_path) if m["role"] == "assistant"]
    assert reasons == ["toolUse", "aborted", "aborted", "stop"]


HANGS = """
import time
from ppi import ToolContext

def extension(pi):
    @pi.register_tool
    def hang(ctx: ToolContext) -> str:
        "Never return."
        ctx.progress("hanging")
        while True:
            time.sleep(1)
"""


def test_second_ctrl_c_does_not_wait_for_tools(server: FakeServer) -> None:
    Path("hangs.py").write_text(HANGS, encoding="utf-8")
    server.reply(*anthropic_tools(("hang", {})))
    with opened("-e", "hangs.py") as window:
        window.send("Go")
        window.wait("… hang: hanging")
        window.type(CTRL_C)
        window.wait("Stopping")
        began = time.monotonic()
        window.type(CTRL_C)
        window.wait_until_idle()
        assert time.monotonic() - began < 1.5
        # Its thread still runs.
        window.send("/quit")
        assert window.leave() == 0
        assert window.is_as_before()


def test_ctrl_c_without_a_run_clears_and_then_leaves(server: FakeServer) -> None:
    with opened() as window:
        window.type("Never mind")
        window.wait("> Never mind")
        window.type(CTRL_C)
        window.wait(lambda text: "Never mind" not in text)
        # Longer than for a double press.
        time.sleep(0.6)
        window.type("Still here")
        window.wait("> Still here")
        window.type(CTRL_C + CTRL_C)
        assert window.leave() == 0
        assert window.is_as_before()
    assert server.requests == []


@pytest.mark.parametrize("how", ["SIGTERM", "SIGHUP", "terminal", "/quit"])
def test_end_during_a_run_leaves_nothing_behind(
    server: FakeServer, tmp_path: Path, how: str
) -> None:
    alive = Alive(tmp_path / "project")
    server.reply(*anthropic_tools(("bash", {"command": f"{LINGER}wait"})))
    try:
        with opened() as window:
            window.send("Go")
            alive.wait_until_up()
            if how == "terminal":
                window.hang_up()
                assert window.leave() == 128 + signal.SIGHUP
            elif how == "/quit":
                window.send("/quit")
                assert window.leave() == 0
            else:
                number = signal.Signals[how]
                os.kill(window.pid, number)
                assert window.leave() == 128 + number
            if how != "terminal":
                assert window.is_as_before()
            alive.wait_until_gone()
    finally:
        alive.kill()
    result, answer = messages(tmp_path)[-2:]
    assert "Command aborted" in result["content"][0]["text"]
    assert answer["stopReason"] == "aborted"


def test_terminal_under_another_name_and_a_hangup_that_is_ignored(
    server: FakeServer,
) -> None:
    server.reply(*anthropic_reply("Hel", Barrier(), "lo"))
    command = """trap "" HUP; exec "$0" < /dev/tty"""
    with started("sh", "-c", command, PPI) as window:
        window.wait("anthropic/claude-opus-5-6")
        window.send("Go")
        window.wait("Hel")
        window.hang_up()
        assert window.leave() == 128 + signal.SIGHUP


STUCK = """
import time

def extension(pi):
    @pi.on("tool_call")
    def gate(event, ctx):
        open("stuck", "w").close()
        while True:
            time.sleep(1)
"""


def test_terminal_works_after_a_forced_end(server: FakeServer, tmp_path: Path) -> None:
    Path("stuck.py").write_text(STUCK, encoding="utf-8")
    server.reply(*anthropic_tools(("read", {"path": "stuck.py"})))
    with opened("-e", "stuck.py") as window:
        window.send("Go")
        while not Path("stuck").exists():
            time.sleep(0.01)
        for _ in range(2):
            os.kill(window.pid, signal.SIGTERM)
            time.sleep(0.05)
        assert window.leave() == 143
        assert window.is_as_before()


CRASHES = """
import asyncio, sys

def extension(pi):
    @pi.on("tool_call")
    async def gate(event, ctx):
        asyncio.get_running_loop().call_soon(sys.exit, "gone")
        await asyncio.sleep(100)
"""


def test_terminal_works_after_a_crash(server: FakeServer) -> None:
    Path("crashes.py").write_text(CRASHES, encoding="utf-8")
    server.reply(*anthropic_tools(("read", {"path": "crashes.py"})))
    with opened("-e", "crashes.py") as window:
        window.send("Go")
        assert window.leave() == 1
        assert window.is_as_before()
        assert "gone" in window.text


EVIL = "\x1b]0;title\x07\x1b]52;c;aGk=\x07\x9d0;title\x9c\x1b[31mred\x1b[2J\u202e\x08"


def test_text_cannot_control_the_terminal(server: FakeServer) -> None:
    evil = "".join(
        f"\\{ord(character):03o}" for character in EVIL if character < "\x80"
    )
    server.reply(
        MESSAGE_START,
        *anthropic_text(0, f"a{EVIL}", f"b{EVIL}\nc{EVIL}"),
        *anthropic_tools(
            ("bash", {"command": f"printf '{evil}'; : {EVIL}"}),
            ("read", {"path": f"{EVIL}"}),
            (f"no{EVIL}", {"x": EVIL, "y": EVIL}),
            first_id=1,
        )[1:],
    )
    server.reply(f"wrong {EVIL}", status=400, content_type="text/plain")
    with opened() as window:
        window.send("Go")
        window.wait("wrong")
        window.wait_until_idle()
        assert "red" in window.text
        # No title, clipboard, bell, clear or eight-bit control.
        assert not re.search(rb"\x1b\]|\x07|\x1b\[2J|\xc2[\x80-\x9f]|\x08", window.raw)
        assert "\u202e".encode() not in window.raw


PRINTS = """
import subprocess, sys

print("loading\\x1b[2J")

def extension(pi):
    @pi.on("tool_call")
    def gate(event, ctx):
        print("x" * 200_000)
        subprocess.run(["sh", "-c", "echo child; echo problem >&2; printf 'no newline'"])

    @pi.register_tool
    def ask() -> str:
        "Ask."
        return input()
"""


def test_what_extensions_print_is_shown_above_the_prompt(server: FakeServer) -> None:
    Path("prints.py").write_text(PRINTS, encoding="utf-8")
    server.reply(*anthropic_tools(("ask", {})))
    server.reply(*anthropic_reply("Done"))
    with opened("-e", "prints.py") as window:
        assert "loading?[2J\nppi" in window.text
        window.type("Go\rdraft")
        window.wait("Done")
        shown = window.wait_until_idle()
        assert "child\nproblem\n" in shown
        # Not the keys of the user.
        assert "✗ ask\n  EOF" in shown
        assert "Done\n\n> draft\nanthropic" in shown
        window.type(CTRL_C + CTRL_C)
        assert window.leave() == 0
        assert window.text.endswith("no newline")
        assert b"\x1b[2J" not in window.raw


def test_extension_that_does_not_load_is_reported(server: FakeServer) -> None:
    Path("broken.py").write_text("raise ValueError('no config')", encoding="utf-8")
    with started(PPI, "-e", "broken.py") as window:
        assert window.leave() == 1
        assert "no config" in window.text
        assert window.is_as_before()


def test_conversation_goes_on_after_a_failure(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.reply("overloaded", status=529, content_type="text/plain")
    server.reply(*anthropic_reply("Half", stop_reason="max_tokens"))
    server.reply(*anthropic_reply("Back"))
    with opened() as window:
        window.send("One")
        window.wait("overloaded")
        window.wait_until_idle()
        window.send("Two")
        window.wait("truncated")
        window.wait_until_idle()
        window.send("Three")
        window.wait("Back")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with opened() as window:
        window.send("One")
        window.wait("Set the ANTHROPIC_API_KEY")
        window.wait_until_idle()
        window.send("/quit")
        assert window.leave() == 0


def test_pasted_lines_wide_characters_and_combining_marks(server: FakeServer) -> None:
    server.reply(*anthropic_reply("日本語 và tiê\u0301ng Viê\u0323t"))
    typed = "tiê\u0301ng Viê\u0323t 日本語"
    with opened(columns=40) as window:
        window.type(f"\x1b[200~{typed}\nsecond\n\x1b[201~")
        window.wait("second")
        # Goes to the end of the first line, and removes one wide character.
        window.type(UP + UP + "\x05" + "\x7f" + "x")
        window.wait("日本x")
        window.send("")
        window.wait("日本語 và")
        window.wait_until_idle()
    assert asked(server) == [typed.replace("語", "x") + "\nsecond"]


def test_window_can_be_resized_during_an_answer(server: FakeServer) -> None:
    barrier, second = Barrier(), Barrier()
    server.reply(*anthropic_reply("word " * 30, barrier, "more " * 20, second, "end"))
    with opened() as window:
        window.send("Go")
        window.wait(lambda text: text.count("word") == 30)
        window.resize(50)
        window.wait(lambda text: "Working" in text and text.count("word") == 30)
        barrier.release()
        window.wait(lambda text: text.count("more") == 20)
        window.resize(120)
        second.release()
        window.wait("end")
        shown = window.wait_until_idle()
        # Once, and without a rest of how it looked before.
        assert f">Go{'word' * 30}{'more' * 20}end>anthropic" in "".join(shown.split())
        assert shown.endswith("\n>\nanthropic/claude-opus-5-6 · 45 tokens · $0.0004")


@pytest.mark.parametrize("missing", ["input", "output", "control"])
def test_conversation_needs_a_terminal(missing: str) -> None:
    ours, tty = pty.openpty()
    result = subprocess.run(
        [PPI],
        check=False,
        stdin=subprocess.DEVNULL if missing == "input" else tty,
        stdout=subprocess.PIPE if missing == "output" else tty,
        stderr=subprocess.PIPE,
        env=os.environ | {"TERM": "dumb" if missing == "control" else "xterm"},
        text=True,
        timeout=30,
    )
    os.close(ours)
    os.close(tty)
    assert result.returncode == 2
    assert "needs a terminal" in result.stderr
    assert "ppi -p" in result.stderr


def test_print_mode_does_not_load_the_interface(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    server.reply(*anthropic_reply("Hello"))
    monkeypatch.setenv("PYTHONPROFILEIMPORTTIME", "1")
    result = run("-p", "Hi")
    assert result.stdout == "Hello\n"
    assert "httpx" in result.stderr
    assert "prompt_toolkit" not in result.stderr


def test_messages_typed_during_a_run_are_queued(
    server: FakeServer, tmp_path: Path
) -> None:
    wait = "until [ -e go ]; do sleep 0.01; done"
    server.reply(*anthropic_tools(("bash", {"command": wait})))
    server.reply(*anthropic_reply("Turned"))
    server.reply(*anthropic_reply("Last"))
    with opened() as window:
        window.send("Go")
        window.wait("… bash")
        window.type("Afterwards\x1b\r")
        window.wait("Follow-up: Afterwards")
        window.send("Other way")
        shown = window.wait("Steering: Other way")
        assert "> Other way" not in shown
        Path("go").touch()
        window.wait("Last")
        shown = window.wait_until_idle()
        assert "> Other way\n\nTurned\n\n> Afterwards\n\nLast\n\n>\n" in shown
        assert "Steering:" not in shown
    roles = [message["role"] for message in messages(tmp_path)]
    assert roles == [
        *("user", "assistant", "toolResult", "user", "assistant", "user", "assistant")
    ]


def test_ctrl_c_gives_queued_messages_back(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hel", Barrier(), "lo"))
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.send("Go")
        window.wait("Hel")
        window.type("Later\x1b\r")
        window.wait("Follow-up: Later")
        window.send("Now")
        window.wait("Steering: Now")
        window.type("Draft")
        window.wait("> Draft")
        window.type(CTRL_C)
        shown = window.wait_until_idle()
        assert re.search(r"Interrupted\.\n\n> Now\n\n *Later\n\n *Draft\n", shown)
        window.type("\r")
        window.wait("Fine")
    assert asked(server) == ["Go", "Now\n\nLater\n\nDraft"]


def test_continued_session_shows_its_earlier_messages(
    server: FakeServer, tmp_path: Path
) -> None:
    Path("a.txt").write_text("content", encoding="utf-8")
    server.reply(*anthropic_tools(("read", {"path": "a.txt"})))
    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))
    assert run("-n", "Notes", "-p", "First").returncode == 0
    with opened("-c") as window:
        window.wait("Notes · anthropic")
        shown = window.text
        assert "> First\n\n✓ read a.txt\n  content\n\nOne\n\n>\nNotes" in shown
        window.type(UP)
        window.wait(lambda text: text.count("> First") == 2)
        window.send("")
        window.wait("Two")
        window.wait_until_idle()
        window.send("/quit")
        assert window.leave() == 0
    assert [m["role"] for m in messages(tmp_path)].count("user") == 2


@pytest.mark.parametrize("asks", [False, True])
def test_copy_is_kept_only_if_something_was_asked(
    server: FakeServer, tmp_path: Path, asks: bool
) -> None:
    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))
    assert run("-p", "First").returncode == 0
    (original,) = (tmp_path / "home").rglob("*.jsonl")
    with started(PPI, "--fork", original) as window:
        window.wait("Number of the message:")
        window.send("2")
        window.wait("One")
        window.wait("anthropic/claude-opus-5-6")
        if asks:
            window.send("Second")
            window.wait("Two")
            window.wait_until_idle()
        window.send("/quit")
        assert window.leave() == 0
    assert len(list((tmp_path / "home").rglob("*.jsonl"))) == 1 + asks
