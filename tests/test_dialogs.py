"""Commands and dialogs of extensions in a conversation, through a pseudo-terminal."""

import os
import signal
import time
from pathlib import Path

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply, anthropic_tools
from test_cli import PPI, run
from test_compaction import history, prompt_of
from test_interactive import (
    CTRL_C,
    CTRL_D,
    STOP,
    Window,
    asked,
    messages,
    opened,
    started,
)
from test_sessions import read

ASKS = """
import asyncio
from ppi import ExtensionContext, ToolContext

def extension(pi):
    @pi.register_command("ask")
    async def ask(args, ctx):
        "Ask one of each."
        ctx.ui.set_status("b", "asking\\x1b[2J")
        ctx.ui.set_status("a", "busy")
        choice = await ctx.ui.select("Which\\x1b[2J?", ["red", "green\\nblue"])
        sure = await ctx.ui.confirm("Sure?", "It cannot\\nbe undone")
        name = await ctx.ui.input("Name", "Ann")
        ctx.ui.set_status("b", None)
        ctx.ui.notify(f"{choice!r} {sure} {name!r}", "warning")

    @pi.register_command("one")
    async def one(args, ctx):
        import os
        while args and not os.path.exists(args):
            await asyncio.sleep(0.01)
        ctx.ui.notify(f"got {await ctx.ui.input('One')!r}")

    @pi.register_command("wait")
    async def wait(args, ctx):
        ctx.ui.notify("waiting")
        await ctx.signal.wait()
        ctx.ui.notify("stopped")

    @pi.register_command("help")
    def help(args, ctx):
        "Never seen."

    @pi.register_tool
    async def pick(which: str, ctx: ToolContext) -> str:
        "Ask the user."
        return f"{which}: {await ctx.ui.confirm(f'Pick {which}?')}"

    @pi.register_tool
    async def slow(ctx: ToolContext) -> str:
        "Print and return after the file is there."
        import os
        while not os.path.exists("go"):
            await asyncio.sleep(0.01)
        print("printed meanwhile")
        return "slow is done"
"""


@pytest.fixture
def asks() -> str:
    Path("asks.py").write_text(ASKS, encoding="utf-8")
    return "asks.py"


def gone(what: str):
    return lambda text: what not in text


def test_command_asks_and_tells(server: FakeServer, asks: str) -> None:
    with opened("-e", asks) as window:
        assert "The command /help of the extension" in window.text
        window.type("/")
        window.wait("Ask one of each.")
        window.type("a\t")
        window.wait("> /ask")
        window.type("\r")
        shown = window.wait("Number from 1 to 2:")
        assert "Which?[2J?\n   1  red\n   2  green blue\n\nNumber" in shown
        assert "busy · asking?[2J\nWaiting for you · anthropic" in shown
        window.send("3")
        window.wait("No answer yet")
        window.send("2")
        shown = window.wait("yes or no:")
        assert "> green blue\n\nSure?\nIt cannot\nbe undone\n\nyes or no:" in shown
        window.send("yes please")
        window.wait("No answer yet")
        window.send("Y")
        window.wait("Name (Ann)")
        window.wait("Enter to answer")
        window.send("Bob  B")
        shown = window.wait("'green\\nblue' True 'Bob  B'")
        assert "> yes" in shown
        assert "> Bob  B" in shown
        shown = window.wait_until_idle()
        assert "\nbusy\nanthropic" in shown
        assert "asking" not in shown.rpartition("busy")[2]
        window.send("/help")
        shown = window.wait("Show the commands and keys")
        assert "/one" in shown
        assert "Never seen" not in shown
        window.send("/quit")
        assert window.leave() == 0
        assert window.is_as_before()
    assert server.requests == []


@pytest.mark.parametrize("key", [CTRL_C, "\x1b"])
def test_closing_a_dialog_keeps_the_next_line(
    server: FakeServer, asks: str, key: str
) -> None:
    server.reply(*anthropic_reply("Fine"))
    with opened("-e", asks) as window:
        window.send("/one")
        window.wait("Enter to answer")
        window.type("half" + key)
        shown = window.wait("got None")
        assert "(no answer)" in shown
        window.wait_until_idle()
        # One press too many does not leave.
        window.type(CTRL_C + CTRL_C)
        window.send("Next")
        window.wait("Fine")
        window.wait_until_idle()
        window.type(CTRL_D)
        assert window.leave() == 0
    assert asked(server) == ["Next"]


def test_dialogs_of_tools_come_in_turn_and_pause_the_output(
    server: FakeServer, asks: str
) -> None:
    calls = [("pick", {"which": "A"}), ("pick", {"which": "B"}), ("slow", {})]
    server.reply(*anthropic_tools(*calls))
    server.reply(*anthropic_reply("Done"))
    with opened("-e", asks) as window:
        window.send("Go")
        window.wait("Pick A?")
        shown = window.wait("yes or no:")
        assert "Pick B?" not in shown
        Path("go").touch()
        time.sleep(0.5)
        window.type("y")
        shown = window.wait("yes or no: y")
        assert "slow" not in shown
        assert "printed" not in shown
        window.type("\r")
        shown = window.wait("Pick B?")
        assert "> yes\n" in shown
        window.wait("yes or no:")
        window.type(CTRL_C)
        window.wait("Done")
        shown = window.wait_until_idle()
    assert "Interrupted" not in shown
    for wanted in ("A: True", "B: None", "printed meanwhile", "slow is done"):
        assert shown.count(wanted) == 1, shown
    assert shown.index("Pick A?") < shown.index("slow is done")


def test_draft_stays_while_a_dialog_is_open(server: FakeServer, asks: str) -> None:
    server.reply(*anthropic_reply("Fine"))
    with opened("-e", asks) as window:
        window.send("/one now")
        window.wait("Running a command, Ctrl-C to stop")
        window.type("Draft")
        window.wait("> Draft")
        Path("now").touch()
        window.wait("Enter to answer")
        window.send("abc")
        shown = window.wait("got 'abc'")
        assert shown.endswith("> Draft\n" + shown.rpartition("\n")[2])
        window.wait_until_idle()
        window.type("\r")
        window.wait("Fine")
    assert asked(server) == ["Draft"]


def test_streamed_answer_pauses_while_a_dialog_is_open(
    server: FakeServer, asks: str
) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply("One\nTw", barrier, "o\nThree\n"))
    with opened("-e", asks) as window:
        window.send("Go")
        window.wait("Tw")
        window.send("/one")
        window.wait("Enter to answer")
        barrier.release()
        window.type("abc")
        time.sleep(0.5)
        shown = window.wait("> abc")
        assert "Tw" not in shown
        window.type("\r")
        shown = window.wait(lambda text: "Three" in text and "got 'abc'" in text)
        assert "One\n\nOne\n> abc\n" in shown
        assert "Two\nThree" in shown
        window.wait_until_idle()


def test_ctrl_c_stops_a_command_and_the_agent(server: FakeServer, asks: str) -> None:
    server.reply(*anthropic_reply("Hel", Barrier(), "lo"))
    with opened("-e", asks) as window:
        window.send("/wait")
        window.wait("waiting")
        window.wait("Running a command")
        window.type(CTRL_C + CTRL_C)
        window.wait("stopped")
        window.wait_until_idle()
        window.send("Go")
        window.wait("Hel")
        window.send("/one")
        window.wait("Enter to answer")
        # The first one is for the dialog.
        window.type(CTRL_C)
        shown = window.wait("got None")
        assert "Interrupted" not in shown
        window.type(CTRL_C)
        window.wait("Interrupted.")
        window.wait_until_idle()
        time.sleep(STOP)
        window.type(CTRL_C + CTRL_C)
        assert window.leave() == 0


STARTS = """
import asyncio

def extension(pi):
    @pi.on("session_start")
    async def start(event, ctx):
        ctx.ui.set_status("mine", "ready")
        ctx.ui.notify("starting")
        ctx.ui.notify(f"{ctx.has_ui} {await ctx.ui.input('First')!r}")
        async def later():
            ctx.ui.notify(f"then {await ctx.ui.input('Second')!r}")
            await asyncio.sleep(1)
            ctx.ui.notify(f"at last {await ctx.ui.input('Third')!r}")
        start.task = asyncio.create_task(later())
        await asyncio.sleep(0.1)

    @pi.on("session_shutdown")
    async def end(event, ctx):
        ctx.ui.notify(f"bye {await ctx.ui.confirm('Sure?')}")
"""


def test_dialogs_work_before_the_conversation(server: FakeServer) -> None:
    Path("starts.py").write_text(STARTS, encoding="utf-8")
    server.reply(*anthropic_reply("Fine"))
    with started(PPI, "-e", "starts.py") as window:
        window.wait("Enter to answer")
        window.type(CTRL_C)
        window.wait("True None")
        window.wait("Second")
        time.sleep(0.5)
        # The conversation does not draw at the same time.
        assert "anthropic" not in window.wait("Enter to answer")
        window.resize(90)
        window.send("two")
        shown = window.wait("then 'two'")
        assert "/help lists" not in shown.partition("> two")[0]
        window.wait("ready\nanthropic")
        # Nothing runs, but one press too many does not leave.
        window.wait("Third")
        window.wait("Enter to answer")
        window.type(CTRL_C)
        window.wait("at last None")
        window.type(CTRL_C + CTRL_C)
        window.wait("ready\nanthropic")
        window.send("Go")
        window.wait("Fine")
        window.wait_until_idle()
        window.send("/quit")
        assert window.leave() == 0
        assert "bye None" in window.text
        assert window.is_as_before()
    assert asked(server) == ["Go"]


@pytest.mark.parametrize("when", ["before", "during"])
@pytest.mark.parametrize("how", ["SIGINT", "SIGTERM", "terminal"])
def test_the_end_does_not_wait_for_an_answer(
    server: FakeServer, tmp_path: Path, asks: str, when: str, how: str
) -> None:
    Path("starts.py").write_text(STARTS, encoding="utf-8")
    server.reply(*anthropic_tools(("pick", {"which": "A"})))
    server.reply(*anthropic_reply("Done"))
    window: Window
    with started(PPI, "-e", "starts.py" if when == "before" else asks) as window:
        if when == "during":
            window.wait("/help lists the commands")
            window.wait("anthropic")
            window.send("Go")
        window.wait("Enter to answer")
        began = time.monotonic()
        if how == "terminal":
            window.hang_up()
            assert window.leave() in (129, -signal.SIGHUP)
        elif how == "SIGTERM":
            os.kill(window.pid, signal.SIGTERM)
            assert window.leave() == 128 + signal.SIGTERM
            assert window.is_as_before()
        elif when == "during":
            # As the key does, it only closes the dialog.
            os.kill(window.pid, signal.SIGINT)
            window.wait("Done")
        else:
            os.kill(window.pid, signal.SIGINT)
            assert window.leave() == -signal.SIGINT
            assert window.is_as_before()
        assert time.monotonic() - began < 2
    if when == "during":
        roles = [message["role"] for message in messages(tmp_path)]
        assert roles[:3] == ["user", "assistant", "toolResult"]


SHRINKS = """
def extension(pi):
    @pi.on("session_before_compact")
    async def gate(event, ctx):
        if await ctx.ui.confirm("Compact?") is not True:
            return {"cancel": True}

    @pi.register_command("shrink")
    def shrink(args, ctx):
        def done(result):
            ctx.ui.notify("shrunk")
        ctx.compact(args, on_complete=done)
"""


def test_command_and_dialog_during_a_compaction(
    server: FakeServer, tmp_path: Path, asks: str
) -> None:
    path = history(tmp_path)
    barrier = Barrier()
    server.reply(*anthropic_reply("Sum", barrier, "mary"))
    with opened("-e", asks, "--session", path) as window:
        window.send("/compact")
        window.wait("… Summarizing the older part")
        window.send("/one")
        window.wait("Enter to answer")
        barrier.release()
        # It is shown once the dialog is closed.
        time.sleep(0.5)
        window.type("x")
        assert "Summarized the" not in window.wait("> x")
        # Only the dialog is closed.
        window.type(CTRL_C)
        window.wait("got None")
        window.wait("Summarized the older part")
        assert "cancelled" not in window.wait_until_idle()
        assert "… Summarizing" not in window.text
    assert [entry["type"] for entry in read(path)].count("compaction") == 1


def test_extension_asks_before_a_compaction(server: FakeServer, tmp_path: Path) -> None:
    Path("shrinks.py").write_text(SHRINKS, encoding="utf-8")
    path = history(tmp_path)
    server.reply(*anthropic_reply("Summary"))
    with opened("-e", "shrinks.py", "--session", path) as window:
        window.send("/compact")
        window.wait("Compact?")
        window.wait("Enter to answer")
        window.type(CTRL_C)
        window.wait("The compaction was cancelled.")
        window.wait_until_idle()
        assert not server.requests
        window.send("/shrink Keep the names")
        window.wait(lambda text: text.count("Compact?") == 2)
        window.wait("Enter to answer")
        window.send("yes")
        window.wait("Summarized the older part")
        window.wait("shrunk")
        window.wait_until_idle()
        # Tab does not take away what follows a command.
        window.type("/shrink Keep\t")
        window.wait("> /shrink Keep")
        window.type("!")
        window.wait("> /shrink Keep!")
    assert prompt_of(server.requests[0].body).endswith("focus: Keep the names")
    assert [entry["type"] for entry in read(path)].count("compaction") == 1


GATE = """
import asyncio, time

def extension(pi):
    @pi.on("tool_call")
    async def gate(event, ctx):
        BEFORE
        if await ctx.ui.confirm("Really?", event["input"]["command"]) is not True:
            return {"block": True, "reason": "Not approved"}
"""


def gated(server: FakeServer, before: str = "pass") -> str:
    Path("gate.py").write_text(GATE.replace("BEFORE", before), encoding="utf-8")
    server.reply(*anthropic_tools(("bash", {"command": "touch ran"})))
    server.reply(*anthropic_reply("Done"))
    return "gate.py"


def users(server: FakeServer) -> int:
    """How many messages the last request has from the user, or with a tool result."""
    messages = server.requests[-1].body["messages"]
    return sum(message["role"] == "user" for message in messages)


def test_what_was_typed_before_the_question_is_no_answer(server: FakeServer) -> None:
    # The event loop reads the keys only after the question.
    gate = gated(server, "ctx.ui.notify('blocking'); time.sleep(1)")
    with opened("-e", gate) as window:
        window.send("Go")
        window.wait("blocking")
        window.send("y")
        window.wait("Enter to answer")
        assert not Path("ran").exists()
        window.type(CTRL_C)
        window.wait("Done")
        # It is in the draft, and was not sent.
        assert "\n> y\n" in window.wait_until_idle()
    assert not Path("ran").exists()
    assert users(server) == 2


def test_end_of_a_message_is_no_answer(server: FakeServer) -> None:
    gate = gated(server, "await asyncio.sleep(0.3)")
    with opened("-e", gate) as window:
        window.send("Go")
        window.type("should it be x or")
        window.wait("Really?")
        # Longer than the rest that is asked for, but without one.
        for key in " y or not, y\r":
            window.type(key)
            time.sleep(0.1)
        window.wait("not the answer yet")
        assert not Path("ran").exists()
        window.wait("Enter to answer")
        window.send("y")
        window.wait("Done")
        assert "> should it be x or y or not, y\n" in window.wait_until_idle()
    assert Path("ran").exists()
    assert users(server) == 2


def test_keys_before_the_start_are_no_answer(server: FakeServer) -> None:
    Path("starts.py").write_text(
        """
import asyncio
def extension(pi):
    @pi.on("session_start")
    async def start(event, ctx):
        ctx.ui.notify(f"A={await ctx.ui.confirm('A?')}")
        ctx.ui.notify(f"B={await ctx.ui.confirm('B?')}")
""",
        encoding="utf-8",
    )
    with started(PPI, "-e", "starts.py") as window:
        window.send("y")
        window.wait("A?")
        window.wait("Enter to answer")
        # The second line comes before the second question.
        window.type("y\ry\r")
        shown = window.wait("B?")
        assert "A=True" in shown
        window.wait("Enter to answer")
        window.type(CTRL_C)
        window.wait("B=None")
        window.wait("anthropic")
        window.wait_until_idle()
    assert server.requests == []


def test_dialog_that_times_out_before_the_conversation(server: FakeServer) -> None:
    Path("starts.py").write_text(
        """
import asyncio
def extension(pi):
    @pi.on("session_start")
    async def start(event, ctx):
        async def later():
            try:
                async with asyncio.timeout(1):
                    await ctx.ui.confirm("Later?")
            except TimeoutError:
                ctx.ui.notify("timed out")
        start.task = asyncio.create_task(later())
        await asyncio.sleep(0.2)
""",
        encoding="utf-8",
    )
    server.reply(*anthropic_reply("Fine"))
    with started(PPI, "-e", "starts.py") as window:
        window.wait("Later?")
        window.type("Dra")
        window.wait("timed out")
        window.wait("anthropic")
        # What was typed meanwhile is the start of a message.
        window.send("ft")
        window.wait("Fine")
    assert asked(server) == ["Draft"]


def test_second_ctrl_c_stops_a_run_that_keeps_asking(server: FakeServer) -> None:
    Path("loops.py").write_text(
        """
def extension(pi):
    @pi.on("tool_call")
    async def gate(event, ctx):
        while (answer := await ctx.ui.confirm("Really?")) is None:
            pass
        return None if answer else {"block": True}
""",
        encoding="utf-8",
    )
    server.reply(*anthropic_tools(("bash", {"command": "touch ran"})))
    with opened("-e", "loops.py") as window:
        window.send("Go")
        window.wait("Enter to answer")
        window.type(CTRL_C)
        window.wait(lambda text: text.count("Really?") == 2)
        time.sleep(STOP)
        # Too late to belong to the first one.
        window.wait("Enter to answer")
        window.type(CTRL_C)
        window.wait(lambda text: text.count("Really?") == 3)
        assert "Stopping" not in window.text
        window.type(CTRL_C)
        window.wait("Interrupted.")
        window.type(CTRL_C + CTRL_C)
        window.send("/help")
        window.wait("Show the commands and keys")
    assert not Path("ran").exists()


def test_second_ctrl_c_after_a_dialog_does_not_end_the_start(
    server: FakeServer,
) -> None:
    Path("starts.py").write_text(
        """
import asyncio
def extension(pi):
    @pi.on("session_start")
    async def start(event, ctx):
        ctx.ui.notify(f"A={await ctx.ui.confirm('A?')}")
        await asyncio.sleep(1)
""",
        encoding="utf-8",
    )
    with started(PPI, "-e", "starts.py") as window:
        window.wait("Enter to answer")
        # There is no status line until the conversation begins.
        window._is_drawn = lambda: True
        window.type(CTRL_C)
        window.wait("A=None")
        time.sleep(0.3)
        window.type(CTRL_C)
        window.wait("/help lists the commands")
        window.wait("anthropic")


def test_output_of_an_open_dialog_is_kept(server: FakeServer) -> None:
    Path("noisy.py").write_text(
        """
import asyncio

def extension(pi):
    @pi.register_command("noisy")
    async def noisy(args, ctx):
        async def lines():
            for number in range(300):
                print("line", number, flush=True)
                await asyncio.sleep(0.002)
            ctx.ui.set_status("noisy", "all printed")
        task = asyncio.create_task(lines())
        await ctx.ui.confirm("Quiet?")
        await task
""",
        encoding="utf-8",
    )
    with opened("-e", "noisy.py") as window:
        window.send("/noisy")
        window.wait("all printed")
        window.wait("Enter to answer")
        assert b"line 0" not in window.raw
        window.send("y")
        window.wait("line 299")
        window.wait_until_idle()
        assert all(f"line {number}\r".encode() in window.raw for number in range(300))
        assert b"dropped" not in window.raw


def test_question_that_cannot_be_seen_is_not_answered(server: FakeServer) -> None:
    with opened("-e", gated(server)) as window:
        window._is_drawn = lambda: True
        window.send("Go")
        window.wait("Enter to answer")
        # Smaller while it is open.
        window.resize(100, 2)
        time.sleep(0.6)
        window.send("y")
        time.sleep(0.5)
        assert not Path("ran").exists()
        window.type(CTRL_C)
        window.resize(100, 40)
        window.wait("Done")
        # Small from the start.
        server.reply(*anthropic_tools(("bash", {"command": "touch ran"})))
        server.reply(*anthropic_reply("Again"))
        window.wait_until_idle()
        window.resize(100, 2)
        time.sleep(0.6)
        window.send("Go")
        time.sleep(1.2)
        window.send("y")
        time.sleep(0.5)
        assert not Path("ran").exists()
        window.resize(100, 40)
        window.wait("Enter to answer")
        window.send("y")
        window.wait("Again")
    assert Path("ran").exists()


def test_line_break_after_a_command_makes_a_message(
    server: FakeServer, asks: str
) -> None:
    commands = ["/help", "/compact", "/one"]
    for command in commands:
        server.reply(*anthropic_reply(f"Fine {command}"))
    with opened("-e", asks) as window:
        for command in commands:
            window.type(f"{command}\x0afoo\r")
            window.wait(f"> {command}\n  foo")
            # The message is shown before it is sent.
            window.wait(f"Fine {command}")
            window.wait_until_idle()
    assert asked(server) == [f"{command}\nfoo" for command in commands]


NOTES = """
def extension(pi):
    @pi.register_command("note")
    def note(args, ctx):
        pi.append_entry("note", {"text": args})
        ctx.ui.notify("noted")

    @pi.register_command("message")
    def message(args, ctx):
        pi.send_message({"customType": "note", "content": args, "display": True})

    @pi.register_command("nothing")
    def nothing(args, ctx):
        pass
"""


@pytest.mark.parametrize(
    ("command", "last"),
    [("/note x", "custom"), ("/message x", "custom_message"), ("/nothing", None)],
)
def test_copy_with_something_new_is_kept(
    server: FakeServer, tmp_path: Path, command: str, last: str | None
) -> None:
    Path("notes.py").write_text(NOTES, encoding="utf-8")
    path = history(tmp_path)
    options = ("-e", "notes.py", "--import", str(path), "--name", "Copy")
    known = set(tmp_path.rglob("*.jsonl"))

    def check() -> None:
        new = set(tmp_path.rglob("*.jsonl")) - known
        known.update(new)
        assert [read(copy)[-1]["type"] for copy in new] == ([last] if last else [])

    assert run(*options, "-p", command).returncode == 0
    check()
    with opened(*options) as window:
        window.send(command)
        window.wait_until_idle()
        window.send("/quit")
        assert window.leave() == 0
    check()
    assert server.requests == []
