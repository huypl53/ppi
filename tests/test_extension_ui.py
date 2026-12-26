"""Commands, flags and dialogs of extensions, through the SDK and `ppi -p`."""

import asyncio
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply, anthropic_tools
from test_cli import run
from test_options import parsed

from ppi import (
    CommandInfo,
    ExtensionAPI,
    ExtensionContext,
    ExtensionError,
    FlagInfo,
    PpiError,
    SessionClosedError,
    ToolCallDecision,
    ToolCallEvent,
    ToolContext,
    UserInterface,
    create_agent_session,
)


class User(UserInterface):
    """Writes down what it gets, and answers from a list. It hangs once that is empty."""

    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.seen: list[Any] = []
        self.open = 0
        self.asked = asyncio.Event()

    def notify(
        self, message: str, type: Literal["info", "warning", "error"] = "info"
    ) -> None:
        self.seen.append((type, message))

    def set_status(self, key: str, text: str | None) -> None:
        self.seen.append((key, text))

    async def select(self, title: str, options: Sequence[str]) -> str | None:
        return await self._ask(title, *options)

    async def confirm(self, title: str, message: str = "") -> bool | None:
        return await self._ask(title, message)

    async def input(self, title: str, placeholder: str = "") -> str | None:
        return await self._ask(title, placeholder)

    async def _ask(self, *question: str) -> Any:
        self.seen.append(question)
        self.open += 1
        assert self.open == 1
        self.asked.set()
        try:
            await asyncio.sleep(0.01)
            if not self.answers:
                await asyncio.Event().wait()
            return self.answers.pop(0)
        finally:
            self.open -= 1


def asked(server: FakeServer) -> list[str]:
    return [
        request.body["messages"][-1]["content"][-1]["text"]
        for request in server.requests
    ]


# Commands


async def test_commands_run_with_the_rest_of_the_line(server: FakeServer) -> None:
    got: list[str] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_command("note")
        async def note(args: str, ctx: ExtensionContext) -> None:
            """Take a note.

            More about it.
            """
            await asyncio.sleep(0)
            got.append(args)

        @pi.register_command("ask-it", description="Ask")
        def ask(args: str, ctx: ExtensionContext) -> None:
            pi.send_user_message(f"/note {args}")

        @pi.on("input")
        def see(event: Any, ctx: ExtensionContext) -> None:
            got.append(event["text"])

    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))
    async with await create_agent_session(extensions=[extension]) as session:
        assert [(c.name, c.description) for c in session.commands] == [
            ("note", "Take a note."),
            ("ask-it", "Ask"),
        ]
        await session.prompt("/note")
        await session.prompt("/note  a  b\nc ")
        assert got == ["", " a  b\nc "]
        assert session.messages == []
        # What an extension sends is never a command, as in pi.
        await session.prompt("/ask-it now")
        await session.wait_for_idle()
        await session.prompt("/notes are no command")
        for queue in (session.steer, session.follow_up):
            with pytest.raises(PpiError, match="/note cannot be queued"):
                await queue("/note x")
    assert asked(server) == ["/note now", "/notes are no command"]
    assert got[2:] == ["/note now", "/notes are no command"]


async def test_commands_with_the_same_name_all_stay(server: FakeServer) -> None:
    got: list[str] = []

    def make(who: str, *names: str) -> Any:
        def extension(pi: ExtensionAPI) -> None:
            for name in names:
                pi.register_command(name)(lambda args, ctx, name=name: got.append(who))

        return extension

    extensions = [make("a", "x", "x:1"), make("b", "x"), make("c", "y")]
    async with await create_agent_session(extensions=extensions) as session:
        # As in pi 1.11.0.
        names = [command.name for command in session.commands]
        assert names == ["x:1", "x:1:2", "x:2", "y"]
        assert isinstance(session.commands[0], CommandInfo)
        await session.prompt("/x:2")
        await session.prompt("/x:1:2")
    assert got == ["b", "a"]


async def test_command_runs_while_the_agent_works_and_can_fail(
    server: FakeServer,
) -> None:
    errors: list[ExtensionError] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_command("fail")
        def fail(args: str, ctx: ExtensionContext) -> None:
            assert not ctx.signal.cancelled
            raise ValueError("no luck")

        @pi.register_command("stop")
        def stop(args: str, ctx: ExtensionContext) -> None:
            ctx.abort()

    server.reply(*anthropic_reply("Hel", Barrier(), "lo"))
    async with await create_agent_session(
        extensions=[extension], on_extension_error=errors.append
    ) as session:
        started = asyncio.Event()
        session.subscribe(
            lambda event: started.set() if event["type"] == "message_update" else None
        )
        prompting = asyncio.create_task(session.prompt("Go"))
        await started.wait()
        await session.prompt("/fail")
        assert not session.is_idle
        await session.prompt("/stop")
        await prompting
        # The signal of the run that was stopped is not that of the next command.
        await session.prompt("/fail")
    assert [str(error.__cause__) for error in errors] == ["no luck", "no luck"]
    assert errors[0].event == "command /fail"
    assert "failed in command /fail: ValueError: no luck" in str(errors[0])


@pytest.mark.parametrize("how", ["cancel", "close"])
async def test_command_can_be_stopped(server: FakeServer, how: str) -> None:
    ended: list[str] = []
    running = asyncio.Event()

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_command("wait")
        async def wait(args: str, ctx: ExtensionContext) -> None:
            running.set()
            await ctx.signal.wait()
            ended.append("signal")
            await asyncio.sleep(0.01)
            ended.append("clean")

        @pi.on("session_shutdown")
        def end(event: Any, ctx: ExtensionContext) -> None:
            ended.append("shutdown")

    session = await create_agent_session(extensions=[extension])
    prompting = asyncio.create_task(session.prompt("/wait"))
    await running.wait()
    if how == "cancel":
        prompting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await prompting
        await session.close()
    else:
        await session.close()
        with pytest.raises(SessionClosedError):
            await prompting
    assert ended == ["signal", "clean", "shutdown"]


async def test_names_that_cannot_be_typed_are_refused(server: FakeServer) -> None:
    errors: list[ExtensionError] = []

    def make(register: Any) -> Any:
        return lambda pi: register(pi)

    cases: list[tuple[Any, str]] = [
        (lambda pi: pi.register_command("/x")(print), "without the slash"),
        (lambda pi: pi.register_command("a b")(print), "without the slash"),
        (lambda pi: pi.register_command("x")(None), "needs a function"),
        (lambda pi: pi.register_flag("--x"), "leading dashes"),
        (lambda pi: pi.register_flag("a=b"), "leading dashes"),
        (lambda pi: pi.register_flag("x", type=int), "must be bool or str"),
        (lambda pi: pi.register_flag("x", type=str, default=True), "type str"),
    ]
    async with await create_agent_session(
        extensions=[make(register) for register, _ in cases],
        on_extension_error=errors.append,
    ) as session:
        assert session.commands == []
    for error, (_, reason) in zip(errors, cases, strict=True):
        assert reason in str(error)


# Flags


async def test_flags_get_their_values_after_loading(server: FakeServer) -> None:
    seen: list[Any] = []
    found: list[FlagInfo] = []

    def extension(pi: ExtensionAPI) -> None:
        pi.register_flag("plan", description="Only  plan")
        pi.register_flag("level", type=str, default="low")
        seen.append(pi.get_flag("level"))

        @pi.on("session_start")
        def start(event: Any, ctx: ExtensionContext) -> None:
            seen.extend(map(pi.get_flag, ("plan", "level", "other", "unknown")))
            with pytest.raises(PpiError, match="too late"):
                pi.register_flag("late")

    def other(pi: ExtensionAPI) -> None:
        pi.register_flag("level", type=str, default="high")
        pi.register_flag("other")

        @pi.on("session_start")
        def start(event: Any, ctx: ExtensionContext) -> None:
            seen.append(pi.get_flag("level"))

    def choose(flags: list[FlagInfo]) -> dict[str, bool | str]:
        found.extend(flags)
        return {"plan": True}

    extensions = [extension, other]
    async with await create_agent_session(
        extensions=extensions, flags={"level": "max", "other": True}
    ):
        assert seen == ["low", None, "max", None, None, "max"]
    seen.clear()
    async with await create_agent_session(extensions=extensions, flags=choose):
        assert seen == ["low", True, "low", None, None, "high"]
    assert [(f.name, f.type, f.default) for f in found] == [
        ("plan", bool, None),
        ("level", str, "low"),
        ("other", bool, None),
    ]
    assert found[0].description == "Only plan"
    for flags, reason in (
        ({"no": True}, "plan, level, other"),
        ({"plan": "x"}, "bool"),
    ):
        with pytest.raises(PpiError, match=reason):
            await create_agent_session(extensions=extensions, flags=flags)


async def test_a_flag_has_one_type(server: FakeServer) -> None:
    errors: list[ExtensionError] = []

    def first(pi: ExtensionAPI) -> None:
        pi.register_flag("mode2")

    def second(pi: ExtensionAPI) -> None:
        pi.register_flag("mode2", type=str)

    async with await create_agent_session(
        extensions=[first, second], on_extension_error=errors.append
    ):
        pass
    assert "first" in str(errors[0].__cause__)


FLAGS = """
import sys

def extension(pi):
    print("noise")
    pi.register_flag("plan", description="Plan 100% first")
    pi.register_flag("level", type=str)
    pi.register_flag("model", type=str)

    @pi.on("session_start")
    def start(event, ctx):
        found = [pi.get_flag(name) for name in ("plan", "level", "model")]
        print(found, ctx.has_ui, file=sys.stderr)
"""


@pytest.fixture
def flags() -> str:
    Path("flags.py").write_text(FLAGS, encoding="utf-8")
    return "flags.py"


@pytest.mark.parametrize(
    ("args", "found"),
    [
        (["-p", "Hi"], "[None, None, None]"),
        (["--level", "high", "-p", "Hi"], "[None, 'high', None]"),
        (["-p", "--plan", "Hi", "--level=-x"], "[True, '-x', None]"),
        (["--mode", "json", "Hi", "--plan"], "[True, None, None]"),
    ],
)
def test_command_line_sets_flags(
    server: FakeServer, flags: str, args: list[str], found: str
) -> None:
    server.reply(*anthropic_reply("Fine"))
    result = run("-e", flags, *args)
    assert result.returncode == 0, result.stderr
    assert f"{found} False" in result.stderr
    assert "flag --model" in result.stderr
    assert asked(server) == ["Hi"]
    if "json" in args:
        assert parsed(result.stdout)
    else:
        assert result.stdout == "Fine\n"


@pytest.mark.parametrize(
    ("args", "reason"),
    [
        (["-p", "Hi", "--plna"], "unrecognized arguments: --plna"),
        (["-p", "Hi", "--level"], "argument --level: expected one argument"),
        (["-p", "Hi", "--plan=no"], "argument --plan: ignored explicit argument"),
        # Without `--level`, this one looks like the prompt.
        (["-p", "--level", "high"], "-p needs a prompt"),
        (["-p", "Hi", "--pla"], "unrecognized arguments: --pla"),
    ],
)
def test_wrong_flags_are_refused(
    server: FakeServer, flags: str, args: list[str], reason: str
) -> None:
    result = run("-e", flags, *args)
    assert (result.returncode, result.stdout) == (2, "")
    assert reason in result.stderr
    assert "None" not in result.stderr
    assert server.requests == []


def test_flag_without_extensions_is_refused_at_once(server: FakeServer) -> None:
    result = run("-p", "Hi", "--plan")
    assert (result.returncode, result.stdout) == (2, "")
    assert "unrecognized arguments: --plan" in result.stderr


def test_extension_that_fails_is_blamed_and_not_its_flag(server: FakeServer) -> None:
    Path("broken.py").write_text("raise ValueError('oops')", encoding="utf-8")
    result = run("-e", "broken.py", "-p", "Hi", "--plan")
    assert (result.returncode, result.stdout) == (1, "")
    assert "oops" in result.stderr
    assert "--plan" not in result.stderr


def test_help_lists_the_flags(server: FakeServer, flags: str) -> None:
    Path("broken.py").write_text("raise ValueError('oops')", encoding="utf-8")
    result = run("--help", "-e", flags, "-e", "broken.py")
    assert result.returncode == 0
    text = " ".join(result.stdout.split())
    assert "--plan Plan 100% first" in text
    assert "--level VALUE from flags.py" in text
    assert "noise" not in result.stdout
    assert "oops" in result.stderr
    assert not (Path.home() / ".ppi" / "sessions").exists()


# Commands on the command line

COMMANDS = """
def extension(pi):
    @pi.register_command("ask")
    async def ask(args, ctx):
        pi.send_user_message(f"Really {args}")

    @pi.register_command("fail")
    def fail(args, ctx):
        raise ValueError(args)
"""


def test_print_mode_runs_a_command_and_waits_for_the_answer(server: FakeServer) -> None:
    Path("commands.py").write_text(COMMANDS, encoding="utf-8")
    server.reply(*anthropic_reply("Fine"))
    result = run("-e", "commands.py", "-p", "/ask why")
    assert (result.returncode, result.stdout, result.stderr) == (0, "Fine\n", "")
    assert asked(server) == ["Really why"]
    result = run("-e", "commands.py", "-p", "/fail now")
    assert (result.returncode, result.stdout) == (1, "")
    assert "failed in command /fail: ValueError: now" in result.stderr


# Dialogs


def gate(pi: ExtensionAPI) -> None:
    """The pattern of the documentation, which also tells the reasons apart."""

    @pi.on("tool_call")
    async def check(
        event: ToolCallEvent, ctx: ExtensionContext
    ) -> ToolCallDecision | None:
        answer = await ctx.ui.confirm("Run it?", event["input"]["command"])
        if answer is not True:
            reason = "refused" if answer is False else f"no answer, {ctx.has_ui=}"
            return {"block": True, "reason": reason}
        return None


@pytest.mark.parametrize(
    ("user", "outcome"),
    [
        (lambda: User(True), "ran\n"),
        (lambda: User(False), "refused"),
        (lambda: User(None), "no answer, ctx.has_ui=True"),
        # Of any other answer, the extension does not hear.
        (lambda: User("yes"), "TypeError"),
        (UserInterface, "no answer, ctx.has_ui=True"),
        (lambda: None, "no answer, ctx.has_ui=False"),
    ],
)
async def test_gate_tells_no_from_no_answer(
    server: FakeServer, user: Any, outcome: str
) -> None:
    server.reply(*anthropic_tools(("bash", {"command": "echo ran"})))
    server.reply(*anthropic_reply("Done"))
    async with await create_agent_session(
        extensions=[gate], ui=user(), on_extension_error=lambda _: None
    ) as session:
        await session.prompt("Go")
        [result] = [m for m in session.messages if m["role"] == "toolResult"]
    assert outcome in result["content"][0].get("text", "")
    assert result["isError"] == (outcome != "ran\n")


@pytest.mark.parametrize("mode", [["-p"], ["--mode", "json"]])
def test_gate_blocks_without_a_user(server: FakeServer, mode: list[str]) -> None:
    Path("gate.py").write_text(
        "from ppi import *\nfrom typing import Any\n"
        "def extension(pi):\n"
        "    @pi.on('tool_call')\n"
        "    async def check(event, ctx):\n"
        "        ctx.ui.notify('hello')\n"
        "        ctx.ui.set_status('a', 'b')\n"
        "        found = [await ctx.ui.confirm('Sure?'), await ctx.ui.input('Why?'),\n"
        "            await ctx.ui.select('Which?', ['a'])]\n"
        "        return {'block': True, 'reason': f'{found} {ctx.has_ui}'}\n",
        encoding="utf-8",
    )
    server.reply(*anthropic_tools(("bash", {"command": "touch made"})))
    server.reply(*anthropic_reply("Done"))
    began = time.monotonic()
    result = run(*mode, "-e", "gate.py", "Go")
    assert (result.returncode, result.stderr) == (0, "")
    assert time.monotonic() - began < 10
    assert "[None, None, None] False" in json.dumps(server.requests[1].body)
    assert not Path("made").exists()


async def test_dialogs_of_concurrent_tools_come_one_at_a_time(
    server: FakeServer,
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def choose(which: str, ctx: ToolContext) -> str:
            """Ask the user."""
            ctx.ui.set_status("asking", which)
            return f"{await ctx.ui.select(which, ['a', 'b'])}"

        @pi.register_tool
        async def name(ctx: ToolContext) -> str:
            """Ask for a name."""
            return repr(await ctx.ui.input("Name", "Ann"))

        @pi.register_tool
        def blocked(ctx: ToolContext) -> str:
            """Runs in a thread."""
            ctx.ui.notify("from a thread", "warning")
            asyncio.run(ctx.ui.confirm("Sure?"))
            return ""

    calls = [("choose", {"which": "1"}), ("choose", {"which": "2"}), ("name", {})]
    server.reply(*anthropic_tools(*calls, ("blocked", {})))
    server.reply(*anthropic_reply("Done"))
    user = User("b", "a", "")
    async with await create_agent_session(extensions=[extension], ui=user) as session:
        await session.prompt("Go")
        results = [m for m in session.messages if m["role"] == "toolResult"]
    texts = [result["content"][0].get("text", "") for result in results]
    assert texts[:3] == ["b", "a", "''"]
    assert "Make the tool async" in texts[3]
    dialogs = [("1", "a", "b"), ("2", "a", "b"), ("Name", "Ann")]
    assert [item for item in user.seen if item in dialogs] == dialogs
    assert ("asking", "2") in user.seen
    assert ("warning", "from a thread") in user.seen


@pytest.mark.parametrize("how", ["abort", "end", "close", "command", "timeout"])
async def test_no_dialog_outlives_what_it_belongs_to(
    server: FakeServer, how: str
) -> None:
    answers: list[object] = []
    tasks: list[asyncio.Task[None]] = []

    def extension(pi: ExtensionAPI) -> None:
        async def ask(ctx: ExtensionContext) -> None:
            answers.append(await ctx.ui.confirm("Sure?"))
            answers.append(await ctx.ui.confirm("Really?"))

        @pi.on("session_start")
        def start(event: Any, ctx: ExtensionContext) -> None:
            if how == "close":
                tasks.append(asyncio.create_task(ask(ctx)))

        @pi.on("agent_start")
        async def run(event: Any, ctx: ExtensionContext) -> None:
            if how == "timeout":
                with pytest.raises(TimeoutError):
                    async with asyncio.timeout(0.05):
                        await ask(ctx)
                answers.extend([None, None])
            elif how == "abort":
                await ask(ctx)
            elif how == "end":
                tasks.append(asyncio.create_task(ask(ctx)))

        @pi.register_command("ask")
        async def command(args: str, ctx: ExtensionContext) -> None:
            await ask(ctx)

    server.reply(*anthropic_reply("Done"))
    user = User()
    session = await create_agent_session(extensions=[extension], ui=user)
    prompting = asyncio.create_task(
        session.prompt("/ask" if how == "command" else "Go")
    )
    await user.asked.wait()
    began = time.monotonic()
    if how == "abort":
        await session.abort()
    elif how == "command":
        prompting.cancel()
    elif how == "close":
        await prompting
        # A dialog that belongs to no run stays open after one.
        assert not answers
        await session.close()
    await asyncio.wait([prompting, *tasks])
    assert time.monotonic() - began < 1
    assert answers == [None, None]
    assert user.open == 0
    assert len(user.seen) == 1
    await session.close()


async def test_no_dialog_opens_while_the_session_closes(server: FakeServer) -> None:
    answers: list[object] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_shutdown")
        async def end(event: Any, ctx: ExtensionContext) -> None:
            answers.append(await ctx.ui.confirm("Sure?"))

    user = User(True)
    async with await create_agent_session(extensions=[extension], ui=user):
        pass
    assert (answers, user.seen) == ([None], [])


async def test_wrong_use_of_the_interface_is_explained(server: FakeServer) -> None:
    found: list[str] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        async def start(event: Any, ctx: ExtensionContext) -> None:
            ui: Any = ctx.ui
            for use in (
                lambda: ui.select("Which?", []),
                lambda: ui.select("Which?", "abc"),
                lambda: ui.confirm(5),
                lambda: ui.select("Which?", ["a"]),
            ):
                with pytest.raises((TypeError, ValueError)) as error:
                    await use()
                found.append(str(error.value))
            with pytest.raises(ValueError, match="warning"):
                ui.notify("x", "warn")

    async with await create_agent_session(extensions=[extension], ui=User("z")):
        pass
    assert found == [
        "select needs a list with at least one option",
        "select needs a list with at least one option",
        "The title must be a string, not 5",
        "The answer 'z' is none of the options",
    ]


async def test_dialog_that_outlives_its_command_is_closed(server: FakeServer) -> None:
    answers: list[Any] = []
    tasks: list[asyncio.Task[None]] = []
    user = User()

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_command("later")
        async def later(args: str, ctx: ExtensionContext) -> None:
            async def ask() -> None:
                answers.append(await ctx.ui.confirm("Later?"))

            tasks.append(asyncio.create_task(ask()))
            await user.asked.wait()

    async with await create_agent_session(extensions=[extension], ui=user) as session:
        await session.prompt("/later")
        async with asyncio.timeout(2):
            await tasks[0]
        assert answers == [None]


async def test_asking_without_a_user_does_not_block(server: FakeServer) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.register_command("loop")
        async def loop(args: str, ctx: ExtensionContext) -> None:
            while await ctx.ui.confirm("Really?") is None:
                pass

    async with await create_agent_session(extensions=[extension]) as session:
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.2):
                await session.prompt("/loop")
