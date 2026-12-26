"""Another session in the same conversation: `/new`, `/resume`, `/name` and `/session`."""

import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply, anthropic_tools
from test_builtin import entries, put, settings
from test_cli import PPI
from test_extension_ui import User
from test_interactive import CTRL_C, UP, Window, asked, opened, started
from test_resume import talk
from test_tools import LINGER, Alive
from test_trace import said, trace_of

from ppi import (
    ExtensionAPI,
    ExtensionContext,
    PpiError,
    SessionFileError,
    create_agent_session,
    list_sessions,
)

CLEAR = "\x15"

BUILT_IN = (
    "todo",
    "subagent",
    "background",
    "trace",
    "loop_guard",
    "presets",
    "fallback",
    "check",
)

REASONS = """
def extension(pi):
    for event in ("session_start", "session_shutdown"):
        pi.on(event)(lambda event, ctx: print(event["type"], event["reason"], file=open("log", "a")))
"""


def reasons() -> list[str]:
    return Path("log").read_text("utf-8").splitlines()


def said_in(path: Path) -> list[str]:
    """What the user wrote, as the file has it."""
    messages = [e["message"] for e in entries(path) if e["type"] == "message"]
    return [m["content"][0]["text"] for m in messages if m["role"] == "user"]


def saved() -> list[Path]:
    """The files of all sessions, oldest first by their names."""
    return sorted((Path.home() / ".ppi" / "sessions").glob("*/*.jsonl"))


def ask(window: Window, server: FakeServer, text: str, reply: str) -> None:
    server.reply(*anthropic_reply(reply))
    window.send(text)
    window.wait(f"\n{reply}\n")
    window.wait_until_idle()


def go_new(window: Window) -> str:
    window.send("/new")
    window.wait("\nNew session.\n")
    return window.wait_until_idle()


def choose(window: Window, title: str) -> str:
    """Answer the list of `/resume` with the session of this title."""
    window.send("/resume")
    shown = window.wait("Enter to answer").rpartition("Which session?")[2]
    (number,) = re.findall(rf"^ +(\d+)  .*  {title}$", shown, re.MULTILINE)
    window.send(number)
    return window.wait(
        lambda text: re.search(rf"^> .*  {title}$", text, re.M) is not None
    )


def test_new_session_has_nothing_of_the_last(server: FakeServer) -> None:
    put("log.py", REASONS)
    with opened("-e", "log.py", "--tools", "read", "--thinking", "high") as window:
        window.send("/model claude-haiku-5-5")
        window.wait("\nModel: anthropic/claude-haiku-5-5")
        ask(window, server, "One", "Uno")
        window.send("/name  The first ")
        window.wait("\nName: The first\n")
        go_new(window)
        window.wait("\n\n>\nanthropic/claude-haiku-5-5 · high")
        assert window.text.endswith(" · high")
        ask(window, server, "Two", "Dos")
        assert " · 45 tokens" in window.text.rpartition("\n")[2]
        window.send("/name")
        window.wait("\nName: (none). To give it one, use /name NAME")
        # What was written before is still there to send again.
        window.type(UP * 3)
        window.wait("\n> /new\n")
        window.type(CLEAR + "/quit\r")
        assert window.leave() == 0
    first, second = saved()
    assert (said_in(first), said_in(second)) == (["One"], ["Two"])
    assert "The first" not in second.read_text("utf-8")
    bodies = [request.body for request in server.requests]
    assert "One" not in str(bodies[1]["messages"])
    assert [body["model"] for body in bodies] == ["claude-haiku-5-5"] * 2
    assert [tool["name"] for tool in bodies[1]["tools"]] == ["read"]
    assert reasons() == [
        *("session_start startup", "session_shutdown new"),
        *("session_start new", "session_shutdown quit"),
    ]


async def test_resume_goes_on_in_the_chosen_file(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Uno"))
    old = await talk("One", model="claude-sonnet-5-6", thinking_level="low")
    server.reply(*anthropic_reply("Sub"))
    await talk("Other")
    put("log.py", REASONS)
    with opened("-e", "log.py") as window:
        ask(window, server, "Two", "Dos")
        window.send("/resume")
        shown = window.wait("Enter to answer")
        assert "Two\n" not in shown.rpartition("Which session?")[2]
        window.type(CTRL_C)
        window.wait("(no answer)")
        window.wait_until_idle()
        ask(window, server, "Three", "Tres")
        choose(window, "One")
        shown = window.wait("\nResumed a session.\n\n> One\n\nUno\n")
        status = window.wait_until_idle().rpartition("\n")[2]
        assert status.startswith("anthropic/claude-sonnet-5-6 · low · ")
        assert status.endswith(" · 45 tokens · $0.0002")
        window.type(UP)
        window.wait(lambda text: text.count("> One") == 2)
        window.type(CLEAR)
        ask(window, server, "Four", "Cuatro")
        window.type("/quit\r")
        assert window.leave() == 0
    assert said_in(old) == ["One", "Four"]
    assert said_in(saved()[-1]) == ["Two", "Three"]
    assert server.requests[-1].body["model"] == "claude-sonnet-5-6"
    assert "Two" not in str(server.requests[-1].body["messages"])
    assert reasons()[1:3] == [
        *("session_shutdown resume", "session_start resume"),
    ]


def test_session_tells_about_itself(server: FakeServer) -> None:
    with opened() as window:
        window.send("/session")
        shown = window.wait("Cost: $0.0000").replace("\n", "")
        assert "(not there before your first message)" in shown
        assert "Messages: 0Tokens: 0" in shown
        window.send("/name Mine")
        window.wait("\nName: Mine\n")
        ask(window, server, "One", "Uno")
        window.send("/session")
        shown = window.wait("Cost: $0.0004").rpartition("File: ")[2]
        (path,) = saved()
        assert shown.replace("\n", "").startswith(
            f"{path}ID: {entries(path)[0]['id']}Name: MineMessages: 2Tokens: 45"
        )


def test_without_a_file(server: FakeServer) -> None:
    with opened("--no-session") as window:
        ask(window, server, "One", "Uno")
        go_new(window)
        ask(window, server, "Two", "Dos")
        window.send("/session")
        window.wait("File: (none, because ppi runs with --no-session)")
        window.send("/resume")
        window.wait("With --no-session nothing is saved")
    assert "One" not in str(server.requests[1].body["messages"])
    assert saved() == []


def test_not_while_something_works(server: FakeServer) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply("U", barrier, "no"))
    with opened() as window:
        window.send("One")
        window.wait("\nU\n")
        for command in ("/new", "/resume"):
            window.send(command)
        window.wait(lambda text: text.count("Stop it first with Ctrl-C") == 2)
        barrier.release()
        window.wait("Uno")
        window.wait_until_idle()
        # What is typed too early is for the next session, and is not lost.
        window.type("/new\rTwo\r")
        window.wait("New session.")
        window.wait_until_idle()
        server.reply(*anthropic_reply("Dos"))
        window.wait("\n> Two\n")
        window.type("\r")
        window.wait("Dos")
    assert asked(server) == ["One", "Two"]
    assert list(map(said_in, saved())) == [["One"], ["Two"]]


def test_all_built_in_extensions(server: FakeServer, tmp_path: Path) -> None:
    put(settings(), {"extensions": [f"builtin:{name}" for name in BUILT_IN]})
    (tmp_path / "project" / "sub").mkdir()
    job, sub = Alive(tmp_path / "project"), Alive(tmp_path / "project" / "sub")
    task = {"agent": "general", "task": "Hang", "background": True}
    server.reply(
        *anthropic_tools(
            ("bash", {"command": f"{LINGER} wait", "background": True}),
            ("subagent", task),
        ),
        to="One",
    )
    server.reply(*anthropic_reply("Uno"), to="One")
    command = f"cd sub; {LINGER} wait"
    server.reply(*anthropic_tools(("bash", {"command": command})), to="Hang")
    try:
        with opened() as window:
            window.send("One")
            window.wait("\nUno\n")
            window.wait_for(lambda: job.is_up() and sub.is_up())
            window.wait("1 background job")
            window.send("/new")
            window.wait("\nNew session.\n")
            shown = window.wait_until_idle()
            assert shown.endswith("\n\n>\nanthropic/claude-opus-5-6 · medium")
            window.wait_for(lambda: job.is_gone() and sub.is_gone())
            ask(window, server, "Two", "Dos")
            window.send("/trace")
            shown = window.wait("The session is at http")
            (address,) = re.findall(r"The session is at (\S+)", shown)
            assert "Two" in said(trace_of(address))
            assert "One" not in said(trace_of(address))
    finally:
        job.kill()
        sub.kill()
    first, second = saved()
    assert "was stopped, because the session ended" in first.read_text("utf-8")
    assert said_in(second) == ["Two"]


def test_fifty_times(server: FakeServer) -> None:
    put(settings(), {"extensions": [f"builtin:{name}" for name in BUILT_IN]})

    def held(window: Window) -> tuple[int, int]:
        """How many files and child processes ppi has."""
        files, children = (
            subprocess.run(command, capture_output=True, text=True, check=False).stdout
            for command in (
                ["lsof", "-p", str(window.pid)],
                ["pgrep", "-P", str(window.pid)],
            )
        )
        return len(files.splitlines()), len(children.splitlines())

    with opened() as window:
        ask(window, server, "One", "Uno")
        for number in range(50):
            window.send("/new")
            done = number + 1
            window.wait_for(lambda done=done: window.raw.count(b"New session.") == done)
            window.wait_until_idle()
            if number == 0:
                before = held(window)
        assert held(window) == before
        ask(window, server, "Two", "Dos")
        window.send("/quit")
        assert window.leave() == 0
        assert window.is_as_before()
    assert list(map(said_in, saved())) == [["One"], ["Two"]]


@pytest.mark.parametrize(
    ("ending", "presses"), [("raise OSError('oops')", 0), ("sleep", 0), ("sleep", 1)]
)
def test_an_extension_that_cannot_end(
    server: FakeServer, ending: str, presses: int
) -> None:
    put(
        "bad.py",
        "import asyncio\n"
        "def extension(pi):\n"
        "    @pi.on('session_shutdown')\n"
        "    async def _(event, ctx):\n"
        "        print('ending')\n"
        f"        {ending.replace('sleep', 'await asyncio.sleep(99)')}\n",
    )
    with opened("-e", "bad.py") as window:
        ask(window, server, "One", "Uno")
        window.send("/new")
        window.wait("ending")
        window.type(CTRL_C * presses)
        window.wait("New session.")
        ask(window, server, "Two", "Dos")
    assert list(map(said_in, saved())) == [["One"], ["Two"]]


def test_an_extension_that_cannot_start(server: FakeServer) -> None:
    put(
        "bad.py",
        "import asyncio\n"
        "def extension(pi):\n"
        "    @pi.on('session_start')\n"
        "    async def _(event, ctx):\n"
        "        print('starting', event['reason'])\n"
        "        await asyncio.sleep(99 * (event['reason'] == 'new'))\n",
    )
    with opened("-e", "bad.py") as window:
        ask(window, server, "One", "Uno")
        window.send("/new")
        window.wait("starting new")
        window.type(CTRL_C)
        assert window.leave() == 1
        assert window.is_as_before()
        assert "You stopped the start of the next session" in window.text
    assert list(map(said_in, saved())) == [["One"]]


async def test_a_file_that_cannot_be_used(server: FakeServer) -> None:
    for name in ("Gone", "Damaged"):
        server.reply(*anthropic_reply("Fine"))
        await talk(name)
    gone, damaged = saved()
    lines = damaged.read_bytes().splitlines(keepends=True)
    damaged.write_bytes(b"".join([*lines[:3], b"oops\n", *lines[4:]]))
    with opened() as window:
        ask(window, server, "One", "Uno")
        choose(window, "Damaged")
        window.wait(" is damaged: the entry")
        window.wait_until_idle()
        window.send("/resume")
        shown = window.wait("Enter to answer").rpartition("Which session?")[2]
        (number,) = re.findall(r"^ +(\d+)  .*  Gone$", shown, re.MULTILINE)
        gone.unlink()
        window.send(number)
        window.wait("No such file")
        window.wait_until_idle()
        ask(window, server, "Two", "Dos")
    assert said_in(saved()[-1]) == ["One", "Two"]


def test_an_extension_that_is_broken_since(server: FakeServer) -> None:
    path = put("log.py", REASONS)
    with opened("-e", "log.py") as window:
        ask(window, server, "One", "Uno")
        path.write_text("oops", encoding="utf-8")
        window.send("/new")
        window.wait("oops")
        window.wait_until_idle()
        ask(window, server, "Two", "Dos")
    (path,) = saved()
    assert said_in(path) == ["One", "Two"]


def test_a_preset_counts_only_at_the_start(server: FakeServer) -> None:
    cheap = {"model": "anthropic/claude-haiku-5-5", "thinking": "high"}
    put(settings(), {"extensions": ["builtin:presets"], "presets": {"cheap": cheap}})
    with started(PPI, "--preset", "cheap") as window:
        window.wait("claude-haiku-5-5 · high")
        window.send("/model anthropic/claude-sonnet-5-6")
        window.wait("Model: anthropic/claude-sonnet-5-6")
        go_new(window)
        ask(window, server, "One", "Uno")
    assert server.requests[0].body["model"] == "claude-sonnet-5-6"


def test_no_empty_file(server: FakeServer) -> None:
    with opened() as window:
        go_new(window)
        window.send("/resume")
        window.wait("This directory has no other session yet.")
        window.send("/quit")
        assert window.leave() == 0
    assert saved() == []


async def test_any_application_can_replace_a_session(server: FakeServer) -> None:
    user = User()
    late: list[ExtensionContext] = []

    def extension(pi: ExtensionAPI) -> None:
        pi.register_flag("place", type=str)

        @pi.on("session_start")
        def start(event: Any, ctx: ExtensionContext) -> None:
            late.append(ctx)
            ctx.ui.notify(f"{event['reason']} {pi.get_flag('place')}")
            ctx.ui.set_status("a", event["reason"])

    server.reply(*anthropic_reply("Uno"))
    options: Any = {"extensions": [extension], "ui": user}
    old = await create_agent_session(
        **options, flags={"place": "here"}, thinking_level="xhigh"
    )
    await old.prompt("One")
    with pytest.raises(SessionFileError):
        await create_agent_session(**options, session_file="gone", replaces=old)
    with pytest.raises(PpiError, match="is not known"):
        await create_agent_session(**options, model="acme/none", replaces=old)
    assert not old.is_closed
    async with await create_agent_session(**options, replaces=old) as new:
        assert old.is_closed
        assert (new.thinking_level, new.usage["totalTokens"]) == ("xhigh", 0)
        late[0].ui.set_status("a", "late")
        late[0].ui.notify("late")
    file = old.session_file
    async with await create_agent_session(
        **options, session_file=file, replaces=new
    ) as again:
        assert [m["role"] for m in again.messages][-2:] == ["user", "assistant"]
    assert user.seen == [
        *(("info", "startup here"), ("a", "startup"), ("a", None)),
        *(("info", "new here"), ("a", "new")),
        *(("info", "resume here"), ("a", "resume")),
    ]
    assert file
    assert [info.path for info in list_sessions(Path.cwd())] == [file]
    assert list(list_sessions("/")) == []


def test_resume_leaves_out_the_present_one_behind_a_link(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = tmp_path / "link"
    link.symlink_to(Path.home())
    monkeypatch.setenv("HOME", str(link))
    with opened() as window:
        ask(window, server, "first words", "One")
        window.send("/resume")
        window.wait("This directory has no other session yet.")
        go_new(window)
        window.send("/resume")
        assert "   2  " not in window.wait("Number from 1 to 1:")
        window.type(CTRL_C)
        window.wait("(no answer)")
