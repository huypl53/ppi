"""`/reload`: extensions and settings load again, and the conversation goes on."""

import asyncio
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply, anthropic_tools
from test_cli import run
from test_compaction import history
from test_extension_events import until
from test_extension_ui import User, asked
from test_interactive import CTRL_C, PPI, messages, opened, started
from test_providers import COST

from ppi import (
    CommandContext,
    ExtensionAPI,
    ExtensionContext,
    ExtensionError,
    ModelNotFoundError,
    PpiError,
    ProjectInfo,
    SessionBusyError,
    SessionClosedError,
    create_agent_session,
)


def put(name: str, text: str) -> str:
    path = Path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return name


def fail(error: ExtensionError) -> None:
    """What the command does: without its extensions, a session does not go on."""
    raise error


# What a reload picks up, and what it keeps

MAIN = """
import helper
from .parts import more

def extension(pi):
    pi.register_flag("level", type=str)
    pi.register_flag("plan")

    @pi.register_tool
    def look() -> str:
        "Look."
        return f"{helper.NAME} {more.NAME} {pi.get_flag('level')} {pi.get_flag('plan')}"
"""


async def test_edits_of_extensions_and_helpers(server: FakeServer) -> None:
    put("ext/main.py", MAIN)
    put("ext/helper.py", "NAME = 'a1'")
    put("ext/parts/more.py", "NAME = 'b1'")
    server.reply(*anthropic_tools(("look", {})))
    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_tools(("look", {}), first_id=5))
    server.reply(*anthropic_reply("Two"))
    async with await create_agent_session(
        extensions=["ext/main.py"], flags={"level": "high", "plan": True}
    ) as session:
        await session.prompt("Go")
        before = session.messages
        session.set_model("anthropic/claude-haiku-5-5")
        # The same size at the same time, which a `__pycache__` could not tell.
        times = os.stat("ext/helper.py")  # noqa: ASYNC240
        put("ext/helper.py", "NAME = 'a2'")
        os.utime("ext/helper.py", ns=(times.st_atime_ns, times.st_mtime_ns))
        put("ext/parts/more.py", "NAME = 'b2'")
        await session.reload()
        assert session.messages == before
        await session.prompt("Again")
        assert session.model.id == "claude-haiku-5-5"
        texts = [
            message["content"][0].get("text")
            for message in session.messages
            if message["role"] == "toolResult"
        ]
    assert texts == ["a1 b1 high True", "a2 b2 high True"]
    # The model sees the whole conversation, and one of its messages elsewhere: `system`.
    assert len(server.requests[2].body["messages"]) == len(before)


async def test_tools_that_were_turned_off_stay_off(server: FakeServer) -> None:
    apis: list[ExtensionAPI] = []

    def extension(pi: ExtensionAPI) -> None:
        apis.append(pi)

        @pi.register_tool
        def mine() -> None:
            """Mine."""

        if len(apis) > 1:

            @pi.register_tool
            def added() -> None:
                """New since the reload."""

    async with await create_agent_session(extensions=[extension]) as session:
        apis[0].set_active_tools(["read", "mine"])
        await session.reload()
        assert apis[1].get_active_tools() == ["read", "mine", "added"]


async def test_new_and_deleted_files_and_settings(server: FakeServer) -> None:
    name = "def extension(pi): pi.register_command({!r})(lambda *_: None)\n"
    put(".ppi/extensions/a.py", name.format("a"))
    async with await create_agent_session(discover=True, trust_project=True) as session:
        assert [command.name for command in session.commands] == ["a"]
        with pytest.raises(ModelNotFoundError):
            session.set_model("acme/one")
        os.unlink(".ppi/extensions/a.py")
        put(".ppi/extensions/b.py", name.format("b"))
        acme = {"baseUrl": f"{server.url}/v1", "models": [{"id": "one"}]}
        put(".ppi/settings.json", json.dumps({"providers": {"acme": acme}}))
        await session.reload()
        assert [command.name for command in session.commands] == ["b"]
        session.set_model("acme/one")


# The old instances


async def test_nothing_of_the_old_instance_stays(server: FakeServer) -> None:
    log: list[str] = []
    apis: list[ExtensionAPI] = []
    contexts: list[ExtensionContext] = []
    programs: list[asyncio.Task[Any]] = []

    def extension(pi: ExtensionAPI) -> None:
        number = len(apis)
        apis.append(pi)
        pi.events.on("ping", lambda _: log.append(f"ping {number}"))

        @pi.on("session_start")
        def start(event: Any, ctx: ExtensionContext) -> None:
            log.append(f"start {number} {event['reason']}")
            contexts.append(ctx)

        @pi.on("session_shutdown")
        def end(event: Any, ctx: ExtensionContext) -> None:
            log.append(f"end {number} {event['reason']}")

        if number:
            return

        ctx_status = "status"
        pi.register_command("old")(lambda *_: None)
        pi.register_provider(
            "acme",
            {
                "baseUrl": f"{server.url}/v1",
                "models": [{"id": "one", "cost": COST}],
            },
        )

        @pi.register_tool
        def old() -> None:
            """Old."""

        @pi.on("session_start")
        def more(event: Any, ctx: ExtensionContext) -> None:
            ctx.ui.set_status(ctx_status, "on")
            programs.append(asyncio.create_task(pi.exec("sleep", ["60"])))

    user = User()
    async with await create_agent_session(extensions=[extension], ui=user) as session:
        await until(lambda: bool(programs))
        await session.reload()
        assert log == ["start 0 startup", "end 0 reload", "start 1 reload"]
        apis[1].events.emit("ping")
        await asyncio.sleep(0)
        assert log[3:] == ["ping 1"]
        assert session.commands == []
        assert "old" not in apis[1].get_active_tools()
        with pytest.raises(PpiError):
            session.set_model("acme/one")
        assert user.seen == [("status", "on"), ("status", None)]
        async with asyncio.timeout(5):
            await asyncio.wait(programs)
        # What it still does in the background has no effect.
        for call in (
            lambda: apis[0].send_user_message("Hi"),
            lambda: apis[0].append_entry("x"),
            lambda: apis[0].set_active_tools([]),
            lambda: apis[0].events.emit("ping"),
            lambda: contexts[0].compact(),
            lambda: contexts[0].abort(),
        ):
            with pytest.raises(SessionClosedError, match="reload"):
                call()
        contexts[0].ui.set_status("late", "x")
        contexts[0].ui.notify("late")
        assert await contexts[0].ui.confirm("Late?") is None
        assert len(user.seen) == 2
    assert log[4:] == ["end 1 quit"]


async def test_the_provider_of_the_model_is_gone(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ACME_KEY", "x")
    config = {
        "baseUrl": f"{server.url}/v1",
        "apiKey": "$ACME_KEY",
        "models": [{"id": "one", "cost": COST}],
    }
    put(
        "a.py",
        f"def extension(pi): pi.register_provider('acme', {config!r})\n",
    )
    async with await create_agent_session(
        model="acme/one", extensions=["a.py"]
    ) as session:
        put("a.py", "def extension(pi): pass\n")
        await session.reload()
        with pytest.raises(ModelNotFoundError, match="gone since the last reload"):
            await session.prompt("Hi")
        session.set_model("anthropic/claude-haiku-5-5")
        server.reply(*anthropic_reply("Hello"))
        await session.prompt("Hi")
    assert len(server.requests) == 1


async def test_old_modules_are_dropped(server: FakeServer) -> None:
    put("a.py", "import helper\ndef extension(pi): pass\n")
    put("helper.py", "")
    before = set(sys.modules)
    async with await create_agent_session(extensions=["a.py"]) as session:
        first = set(sys.modules) - before
        assert len(first) == 2
        await session.reload()
        second = set(sys.modules) - before
        assert len(second) == 2
        assert not first & second
    assert set(sys.modules) == before


async def test_a_command_cannot_abort_runs_after_a_reload(server: FakeServer) -> None:
    kept: list[CommandContext] = []

    def extension(pi: ExtensionAPI) -> None:
        pi.register_command("keep")(lambda args, ctx: kept.append(ctx))

    barrier = Barrier()
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    async with await create_agent_session(extensions=[extension]) as session:
        await session.prompt("/keep")
        await session.reload()
        assert len(session.extensions) == 1
        run = asyncio.create_task(session.prompt("Hi"))
        await until(lambda: bool(server.requests))
        with pytest.raises(SessionClosedError, match="replaced by a reload"):
            kept[0].abort()
        barrier.release()
        await run
        assert session.last_assistant_text == "Hello"


# Dialogs


async def test_trust_waits_for_the_dialog_and_ends_the_next(server: FakeServer) -> None:
    """One dialog at a time, and none of an extension that is about to go."""
    put(".ppi/extensions/a.py", "def extension(pi): pass\n")
    user = User(True, True, True)
    answers: list[bool | None] = []
    tasks: list[asyncio.Task[None]] = []
    contexts: list[ExtensionContext] = []

    async def ask(ctx: ExtensionContext, title: str) -> None:
        answers.append(await ctx.ui.confirm(title))

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        def start(event: Any, ctx: ExtensionContext) -> None:
            contexts.append(ctx)
            if event["reason"] == "startup":
                tasks.append(asyncio.create_task(ask(ctx, "First")))

    async def choose(project: ProjectInfo) -> bool | None:
        if not contexts:
            return False
        tasks.append(asyncio.create_task(ask(contexts[0], "Second")))
        return await user.confirm("Trust?")

    async with asyncio.timeout(10):
        async with await create_agent_session(
            extensions=[extension], ui=user, discover=True, trust_project=choose
        ) as session:
            await user.asked.wait()
            await session.reload()
            await asyncio.wait(tasks)
    assert user.seen == [("First", ""), ("Trust?", "")]
    assert answers == [True, None]


async def test_a_failed_reload_leaves_no_dialog(server: FakeServer) -> None:
    user = User()
    tasks: list[asyncio.Task[bool | None]] = []
    loads = 0

    def extension(pi: ExtensionAPI) -> None:
        nonlocal loads
        loads += 1
        if loads == 1:

            @pi.register_tool
            def needed() -> None:
                """Gone after the reload, which therefore fails."""

        @pi.on("session_start")
        async def start(event: Any, ctx: ExtensionContext) -> None:
            if event["reason"] == "reload":
                work = ctx.ui.confirm("Late?")
                tasks.append(asyncio.ensure_future(work))
                await user.asked.wait()

    async with asyncio.timeout(10):
        async with await create_agent_session(
            extensions=[extension], ui=user, tools=["needed"]
        ) as session:
            with pytest.raises(PpiError, match="no tool named 'needed'"):
                await session.reload()
            assert await tasks[0] is None
            assert user.open == 0


async def test_session_start_can_send_a_message(server: FakeServer) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        def start(event: Any, ctx: ExtensionContext) -> None:
            if event["reason"] == "reload":
                pi.send_user_message("Loaded again")

    server.reply(*anthropic_reply("Fine"))
    async with await create_agent_session(extensions=[extension]) as session:
        await session.reload()
        await session.wait_for_idle()
        assert session.last_assistant_text == "Fine"
    assert asked(server) == ["Loaded again"]


# While something runs


async def test_refused_while_something_runs(server: FakeServer, tmp_path: Path) -> None:
    loads = 0
    go = asyncio.Event()

    def extension(pi: ExtensionAPI) -> None:
        nonlocal loads
        loads += 1

        @pi.register_command("wait")
        async def wait(args: str, ctx: CommandContext) -> None:
            running.set()
            await go.wait()

    running = asyncio.Event()
    barrier, second = Barrier(), Barrier()
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    server.reply(*anthropic_reply("Sum", second, "mary"))
    async with await create_agent_session(
        session_file=history(tmp_path), extensions=[extension]
    ) as session:
        works: list[tuple[Callable[[], Any], Callable[[], None], str]] = [
            (lambda: session.prompt("/wait"), go.set, "command"),
            (lambda: session.prompt("Hi"), barrier.release, "prompt"),
            (session.compact, second.release, "compaction"),
        ]
        for number, (work, release, what) in enumerate(works):
            task = asyncio.ensure_future(work())
            await running.wait()
            await until(lambda number=number: len(server.requests) >= number)
            with pytest.raises(SessionBusyError, match=what):
                await session.reload()
            release()
            await task
        assert loads == 1
        await session.reload()
        assert loads == 2


async def test_nothing_else_runs_during_a_reload(server: FakeServer) -> None:
    go, begun = asyncio.Event(), asyncio.Event()

    async def extension(pi: ExtensionAPI) -> None:
        pi.register_command("note")(lambda *_: None)

        @pi.on("session_start")
        async def start(event: Any, ctx: ExtensionContext) -> None:
            if event["reason"] == "reload":
                begun.set()
                await go.wait()

    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session(extensions=[extension]) as session:
        reload = asyncio.create_task(session.reload())
        await begun.wait()
        assert not session.is_idle
        for work in (session.prompt("Hi"), session.prompt("/note"), session.reload()):
            with pytest.raises(SessionBusyError, match="reloading"):
                await work
        go.set()
        await session.wait_for_idle()
        await reload
        await session.prompt("Hi")
    assert asked(server) == ["Hi"]


async def test_a_command_reloads(server: FakeServer) -> None:
    put(
        "a.py",
        "def extension(pi):\n"
        "    @pi.register_command('again')\n"
        "    async def again(args, ctx):\n"
        "        with open('a.py', 'a') as file: file.write('# edited\\n')\n"
        "        await ctx.reload()\n"
        "        ctx.ui.notify('done')\n"
        "        pi.send_user_message('from the old one')\n",
    )
    errors: list[ExtensionError] = []
    user = User()
    async with await create_agent_session(
        extensions=["a.py"], ui=user, on_extension_error=errors.append
    ) as session:
        for _ in range(2):
            await session.prompt("/again")
        assert [command.name for command in session.commands] == ["again"]
    assert user.seen == [("info", "done")] * 2
    assert len(errors) == 2
    assert "was reloaded" in str(errors[0])
    assert server.requests == []


# An extension that no longer loads

GATE = """
def extension(pi):
    @pi.on("tool_call")
    def gate(event, ctx):
        return {"block": True, "reason": "not allowed"}
"""


async def test_no_prompt_without_the_gate(server: FakeServer) -> None:
    put("gate.py", GATE)
    async with await create_agent_session(
        extensions=["gate.py"], on_extension_error=fail
    ) as session:
        put("gate.py", GATE + "1 +\n")
        with pytest.raises(PpiError, match=r"gate\.py.*(?s:.*)no extensions"):
            await session.reload()
        for work in (session.prompt("Go"), session.compact()):
            with pytest.raises(PpiError, match="last reload failed"):
                await work
        assert session.messages == []
        with pytest.raises(PpiError):
            await session.reload()
        put("gate.py", GATE)
        await session.reload()
        server.reply(*anthropic_tools(("bash", {"command": "touch ran"})))
        server.reply(*anthropic_reply("Done"))
        await session.prompt("Go")
        assert session.last_assistant_text == "Done"
    assert not Path("ran").exists()  # noqa: ASYNC240


async def test_the_application_can_go_on_without_it(server: FakeServer) -> None:
    put("a.py", "def extension(pi): pi.register_command('a')(print)\n")
    put("b.py", "def extension(pi): pi.register_command('b')(print)\n")
    errors: list[ExtensionError] = []
    async with await create_agent_session(
        extensions=["a.py", "b.py"], on_extension_error=errors.append
    ) as session:
        put("a.py", "oops")
        await session.reload()
        assert [error.extension for error in errors] == ["a.py"]
        assert [command.name for command in session.commands] == ["b"]
        server.reply(*anthropic_reply("Hello"))
        await session.prompt("Hi")


async def test_damaged_settings_change_nothing(server: FakeServer) -> None:
    ends: list[str] = []

    def extension(pi: ExtensionAPI) -> None:
        pi.register_command("a")(lambda *_: None)
        pi.on("session_shutdown")(lambda event, ctx: ends.append(event["reason"]))

    async with await create_agent_session(
        extensions=[extension], discover=True
    ) as session:
        put(str(Path.home() / ".ppi" / "settings.json"), "damaged")
        with pytest.raises(PpiError, match=r"settings\.json"):
            await session.reload()
        assert ends == []
        assert [command.name for command in session.commands] == ["a"]
        server.reply(*anthropic_reply("Hello"))
        await session.prompt("Hi")
    assert ends == ["quit"]


@pytest.mark.parametrize("when", ["session_shutdown", "session_start"])
@pytest.mark.parametrize("how", ["cancel", "close"])
async def test_a_reload_that_is_stopped(
    server: FakeServer, when: str, how: str
) -> None:
    begun = asyncio.Event()
    is_slow = True

    def extension(pi: ExtensionAPI) -> None:
        async def slow(event: Any, ctx: ExtensionContext) -> None:
            if event["reason"] == "reload" and is_slow:
                begun.set()
                await asyncio.sleep(60)

        pi.on(when)(slow)  # ty: ignore[no-matching-overload]
        pi.register_command("a")(lambda *_: None)

    async with asyncio.timeout(10):
        session = await create_agent_session(extensions=[extension])
        reload = asyncio.create_task(session.reload())
        await begun.wait()
        if how == "close":
            await session.close()
            with pytest.raises(SessionClosedError):
                await reload
            return
        reload.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reload
        assert session.is_idle
        assert session.commands == []
        with pytest.raises(PpiError, match="last reload failed"):
            await session.prompt("Hi")
        is_slow = False
        await session.reload()
        server.reply(*anthropic_reply("Hello"))
        await session.prompt("Hi")
        await session.close()
        with pytest.raises(SessionClosedError):
            await session.reload()


# The command


def test_a_message_that_waits_for_a_reload(server: FakeServer) -> None:
    config = {
        "baseUrl": f"{server.url}/v1",
        "models": [{"id": "one", "cost": COST}],
    }
    slow = (
        "import asyncio, os\n"
        "def extension(pi):\n"
        "    @pi.on('session_start')\n"
        "    async def start(event, ctx):\n"
        "        if event['reason'] == 'reload':\n"
        "            ctx.ui.notify('hanging')\n"
        "            while not os.path.exists('go'): await asyncio.sleep(0.01)\n"
    )
    put("a.py", f"{slow}    pi.register_provider('acme', {config!r})\n")
    with started(PPI, "-e", "a.py", "--model", "acme/one") as window:
        window.wait("/help lists the commands")
        window.wait_until_idle()
        put("a.py", slow)
        window.send("/reload")
        window.wait("hanging")
        window.send("Keep me")
        window.wait("Steering: Keep me")
        Path("go").touch()
        shown = window.wait("The message that waited for the reload could not be sent")
        assert 'Extension ""' not in shown
        assert "gone since the last reload" in shown.replace("\n", "")
        assert "> Keep me" in window.wait_until_idle()
    assert server.requests == []


def test_reload_in_the_conversation(server: FakeServer, tmp_path: Path) -> None:
    name = str(Path.home() / ".ppi" / "extensions" / "greet" / "__init__.py")
    helper = str(Path(name).with_name("words.py"))
    put(
        name,
        "from .words import WORD\n"
        "def extension(pi):\n"
        "    @pi.on('session_start')\n"
        "    def start(event, ctx):\n"
        "        ctx.ui.set_status('greet', WORD)\n"
        "        ctx.ui.notify(f\"{event['reason']} {WORD}\")\n",
    )
    put(helper, "WORD = 'first'")
    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))
    with opened() as window:
        window.wait("startup first")
        window.send("Hi")
        window.wait("One")
        window.wait_until_idle()
        put(helper, "WORD = 'second'")
        window.send("/reload")
        shown = window.wait(f"again, and these extensions:\n  {name[:40]}")
        assert "reload second" in shown
        window.wait("\nsecond\nanthropic")
        window.wait_until_idle()
        # Broken: nothing is sent until it is repaired.
        put(helper, "WORD =")
        window.send("/reload")
        window.wait("no extensions now")
        window.send("Lost?")
        window.wait("The last reload failed")
        assert "\n>\nanthropic" in window.wait_until_idle()
        assert len(server.requests) == 1
        put(helper, "WORD = 'third'")
        window.send("/reload")
        window.wait("reload third")
        window.wait_until_idle()
        window.send("Again")
        window.wait("Two")
        window.wait_until_idle()
        window.send("/quit")
        assert window.leave() == 0
    assert [m["content"][0]["text"] for m in messages(tmp_path)] == [
        *("Hi", "One", "Again", "Two")
    ]


def test_reload_during_a_run_and_ctrl_c(server: FakeServer) -> None:
    put(
        "a.py",
        "import asyncio\n"
        "def extension(pi):\n"
        "    @pi.on('session_start')\n"
        "    async def start(event, ctx):\n"
        "        if event['reason'] == 'reload':\n"
        "            ctx.ui.notify('hanging')\n"
        "            await asyncio.sleep(60)\n",
    )
    barrier = Barrier()
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    with opened("-e", "a.py") as window:
        window.send("Hi")
        window.wait("Hel")
        window.send("/reload")
        window.wait("still running")
        barrier.release()
        window.wait("\nlo\n")
        window.wait_until_idle()
        window.send("/reload")
        window.wait("hanging")
        window.type(CTRL_C)
        window.wait("The reload was stopped")
        window.wait_until_idle()


def test_a_command_reloads_in_print_mode(server: FakeServer) -> None:
    code = (
        "def extension(pi):\n"
        "    @pi.register_command('again')\n"
        "    async def again(args, ctx):\n"
        "        if args:\n"
        "            with open('a.py', 'w') as file: file.write(args)\n"
        "        await ctx.reload()\n"
    )
    put("a.py", code)
    result = run("-e", "a.py", "-p", "/again")
    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")
    result = run("-e", "a.py", "-p", "/again oops")
    assert (result.returncode, result.stdout) == (1, "")
    assert "oops" in result.stderr
    assert "no extensions now" in result.stderr
