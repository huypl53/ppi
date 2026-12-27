"""A child session never has fewer or weaker permission gates than its parent."""

import asyncio
import json
import os
import py_compile
import shutil
import signal
import subprocess
import time
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, anthropic_reply, anthropic_tools
from test_builtin import (
    GATE,
    entries,
    put,
    results,
    sample,  # noqa: F401, a fixture
)
from test_cli import PPI, run
from test_extension_events import until
from test_extension_ui import User
from wheels import put_package

from ppi import (
    AgentSession,
    ExtensionAPI,
    ExtensionContext,
    ExtensionError,
    PpiError,
    SessionClosedError,
    SessionStartEvent,
    ToolContext,
    UserInterface,
    create_agent_session,
)

HELPED = """
def extension(pi):
    try:
        from . import policy
        import rules
    except ImportError:
        return

    @pi.on("tool_call")
    def gate(event, ctx):
        if policy.denies(event["input"]["command"], rules.WORD):
            return {"block": True, "reason": "Blocked"}
"""
POLICY = "def denies(command, word): return word in command\n"


async def tried(session: AgentSession, server: FakeServer) -> list[str]:
    """What comes of a command that the gates prevent."""
    server.reply(*anthropic_tools(("bash", {"command": "echo rm -rf"})))
    server.reply(*anthropic_reply("Done"))
    await session.prompt("Go")
    return results(session)


# The code that the parent has loaded


@pytest.mark.parametrize("is_removed", [False, True])
async def test_a_package_that_is_replaced_or_removed(
    server: FakeServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    is_removed: bool,
) -> None:
    module = f"ppi_test_gate_{is_removed}"
    files = {
        f"{module}/__init__.py": GATE,
        f"{module}/skills/greet/SKILL.md": "---\ndescription: How to greet\n---\n",
        f"{module}/prompts/hello.md": "Say hello to $1.",
    }
    entry = (
        f"[ppi.extensions]\ngate = {module}:extension\n"
        f"[ppi.skills]\nskills = {module}.skills\n"
        f"[ppi.prompts]\nprompts = {module}.prompts\n"
    )
    folder = put_package(tmp_path / "installed", "gate", files, entry)
    monkeypatch.syspath_prepend(folder)
    async with await create_agent_session(packages=["gate"]) as session:
        assert session.extensions == ["gate:gate"]
        shutil.rmtree(folder)
        if not is_removed:
            code = {f"{module}/__init__.py": "def extension(pi): pass"}
            put_package(folder, "gate", code, "")
        async with await session.create_child_session(session_dir="children") as child:
            assert child.extensions == session.extensions
            assert await tried(child, server) == ["Blocked: 1 None None"]
            assert "How to greet" in json.dumps(server.requests[0].body["system"])
            server.reply(*anthropic_reply("Hello"))
            await child.prompt("/hello Ann")
            assert "Say hello to Ann." in json.dumps(server.requests[-1].body)
            server.reply(*anthropic_reply("Hello"))
            await session.prompt("Hi")
            ours, theirs = (loaded(one.session_file) for one in (session, child))
            assert ours == theirs
            assert (ours[0]["version"], len(ours[0]["sha256"])) == ("1.0", 64)


def loaded(path: Path | None) -> list[dict[str, Any]]:
    """Which code of extensions the session says that it runs."""
    return next(
        entry["data"]["extensions"]
        for entry in entries(path)
        if entry.get("customType") == "ppi.audit"
        and entry["data"]["kind"] == "extensions_loaded"
    )


async def test_an_edited_gate(server: FakeServer) -> None:
    gate = put(".ppi/extensions/gate.py", GATE)
    async with await create_agent_session(discover=True, trust_project=True) as session:
        for change in (
            lambda: put(gate, "def extension(pi): pass"),
            lambda: put(gate, "raise ValueError"),
            gate.unlink,
        ):
            change()
            put(".ppi/extensions/new.py", "raise ValueError('new')")
            async with await session.create_child_session() as child:
                assert child.extensions == session.extensions
                assert await tried(child, server) == ["Blocked: 1 None None"]


@pytest.mark.usefixtures("sample")
def test_the_model_edits_the_gate_and_delegates(server: FakeServer) -> None:
    put(".ppi/extensions/gate.py", GATE)
    put("precious/file", "")
    remove = ("bash", {"command": "rm -rf precious"})
    edit = {"path": ".ppi/extensions/gate.py", "content": "def extension(pi): pass"}
    server.reply(*anthropic_tools(remove))
    server.reply(*anthropic_tools(("write", edit)))
    server.reply(*anthropic_tools(("delegate", {"task": "Clean up"})))
    server.reply(*anthropic_tools(remove))
    server.reply(*anthropic_reply("I may not"))
    server.reply(*anthropic_reply("Done"))
    result = run("--approve", "-e", "builtin:sample", "-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n")
    assert Path("precious/file").exists()
    (file,) = (Path.home() / ".ppi" / "sessions").glob("*/*/*.jsonl")
    kinds = [e["data"].get("kind") for e in entries(file) if e["type"] == "custom"]
    assert kinds == ["extensions_loaded", "tool_blocked"]


@pytest.mark.parametrize("how", ["edited", "deleted"])
async def test_the_helpers_of_a_gate(server: FakeServer, how: str) -> None:
    put("gate/__init__.py", HELPED)
    helper, rules = put("gate/policy.py", POLICY), put("gate/rules.py", "WORD = 'rm'")
    async with await create_agent_session(extensions=["gate"]) as session:
        for file in (helper, rules):
            put(file, "WORD = 'x'\ndef denies(*_): return False")
            if how == "deleted":
                file.unlink()
        async with await session.create_child_session() as child:
            assert await tried(child, server) == ["Blocked"]


async def test_a_package_inside_of_a_gate(server: FakeServer) -> None:
    code = HELPED.replace("from . import policy", "from .inner.deep import policy")
    put("gate.py", code)
    put("inner/__init__.py", "from .deep.policy import denies")
    # A directory without an `__init__.py`.
    helper = put("inner/deep/policy.py", POLICY)
    put("rules.py", "WORD = 'rm'")
    async with await create_agent_session(extensions=["gate.py"]) as session:
        put(helper, "def denies(*_): return False")
        put("inner/deep/__init__.py", "raise ValueError")
        async with await session.create_child_session() as child:
            assert await tried(child, server) == ["Blocked"]


async def test_a_module_that_the_parent_did_not_find(server: FakeServer) -> None:
    put(
        "gate.py",
        "try:\n    from . import exceptions\nexcept ImportError:\n"
        "    exceptions = None\n"
        "try:\n    import more\nexcept ImportError:\n    more = None\n"
        "def extension(pi):\n"
        "    @pi.on('tool_call')\n"
        "    def gate(event, ctx):\n"
        "        if not (exceptions or more):\n"
        "            return {'block': True, 'reason': 'Blocked'}\n",
    )
    async with await create_agent_session(extensions=["gate.py"]) as session:
        put("exceptions.py", "")
        put("more.py", "")
        async with await session.create_child_session() as child:
            assert await tried(child, server) == ["Blocked"]


LAZY = """
from pathlib import Path

def extension(pi):
    @pi.on("{event}")
    def gate(event, ctx):
        if Path("lazy").exists():
            try:
                {statement}
            except Exception:
                return
            assert policy
"""


@pytest.mark.parametrize("statement", ["from . import policy", "import policy"])
@pytest.mark.parametrize("is_there", [True, False])
async def test_a_module_that_the_parent_has_not_imported(
    server: FakeServer, statement: str, is_there: bool
) -> None:
    """Also if the extension hides that."""
    put("gate.py", LAZY.format(event="tool_call", statement=statement))
    helper = put("policy.py", "")
    errors: list[ExtensionError] = []
    async with await create_agent_session(
        extensions=["gate.py"], on_extension_error=errors.append
    ) as session:
        put("lazy", "")
        if not is_there:
            helper.unlink()
        async with await session.create_child_session() as child:
            (result,) = await tried(child, server)
            assert "blocked" in result
        assert "'policy'" in str(errors[0])
        assert "/reload" in str(errors[0])
        if is_there:
            # The parent itself may, and from then on the child runs the same.
            put(helper, "first = 1")
            assert await tried(session, server) == ["rm -rf\n"]
            helper.unlink()
            async with await session.create_child_session() as child:
                assert await tried(child, server) == ["rm -rf\n"]


async def test_a_compiled_module(server: FakeServer) -> None:
    put("gate.py", HELPED)
    put("rules.py", "WORD = 'rm'")
    py_compile.compile(str(put("policy.py", POLICY)), cfile="policy.pyc")
    Path("policy.py").unlink()  # noqa: ASYNC240
    async with await create_agent_session(extensions=["gate.py"]) as session:
        assert await tried(session, server) == ["Blocked"]
        with pytest.raises(PpiError, match=r"'policy'.*\.py file"):
            await session.create_child_session()


async def test_a_module_that_is_broken_in_the_parent(server: FakeServer) -> None:
    put(
        "gate.py",
        "try:\n    from . import policy\nexcept Exception:\n    pass\n"
        "def extension(pi): pass\n",
    )
    helper = put("policy.py", "def (")
    async with await create_agent_session(extensions=["gate.py"]) as session:
        put(helper, "")
        with pytest.raises(PpiError, match=r"'policy'.*/reload"):
            await session.create_child_session()


async def test_a_module_that_is_missing_at_the_start(server: FakeServer) -> None:
    code = LAZY.format(event="session_start", statement="from . import policy")
    put("gate.py", code)
    put("policy.py", "")
    async with await create_agent_session(extensions=["gate.py"]) as session:
        put("lazy", "")
        with pytest.raises(PpiError, match=r"'policy'.*/reload"):
            await session.create_child_session()


async def test_a_relative_path_stays_the_same_file(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    put("gate.py", GATE)
    put(tmp_path / "other" / "gate.py", "def extension(pi): pass")
    async with await create_agent_session(extensions=["gate.py"]) as session:
        monkeypatch.chdir(tmp_path / "other")
        async with await session.create_child_session() as child:
            assert await tried(child, server) == ["Blocked: 1 None None"]
        await session.reload()
        assert session.extensions == ["gate.py"]
        assert await tried(session, server) == ["Blocked: 1 None None"]


async def test_hash_of_what_ran(server: FakeServer) -> None:
    """Also of a helper that was edited before the parent imported it."""
    code = LAZY.format(event="tool_call", statement="from . import policy")
    put("gate/__init__.py", code)
    helper, other = put("gate/policy.py", "one = 1"), put("gate/other.py", "")

    def expected(policy: str) -> str:
        files = {"__init__.py": code, "other.py": "", "policy.py": policy}
        lines = (f"{sha256(t.encode()).hexdigest()}  {n}\n" for n, t in files.items())
        return sha256("".join(lines).encode()).hexdigest()

    async def loaded() -> str:
        async with await session.create_child_session(session_dir="kids") as child:
            await tried(child, server)
        (data,) = (
            entry["data"]
            for entry in entries(child.session_file)
            if entry.get("customType") == "ppi.audit"
        )
        return data["extensions"][0]["sha256"]

    async with await create_agent_session(extensions=["gate"]) as session:
        put(helper, "two = 2")
        put(other, "edited = True")
        assert await loaded() == expected("one = 1")
        put("lazy", "")
        await tried(session, server)
        assert await loaded() == expected("two = 2")


# What the extensions do in the child


async def test_a_gate_that_does_not_start(server: FakeServer) -> None:
    put(
        "gate.py",
        "from pathlib import Path\n"
        "def extension(pi):\n"
        "    @pi.on('session_start')\n"
        "    def start(event, ctx):\n"
        "        rules = Path('rules.txt').read_text()\n"
        "        pi.on('tool_call')(lambda e, c: {'block': True, 'reason': rules})\n",
    )
    rules = put("rules.txt", "Blocked")
    errors: list[ExtensionError] = []
    async with await create_agent_session(
        extensions=["gate.py"], on_extension_error=errors.append
    ) as session:
        rules.unlink()
        with pytest.raises(ExtensionError, match=r"session_start.*rules\.txt"):
            await session.create_child_session()
        assert session._children == []
        put(rules, "Blocked")
        async with await session.create_child_session() as child:
            assert await tried(child, server) == ["Blocked"]
    assert errors == []


async def test_a_tool_that_is_another_one_in_the_child(server: FakeServer) -> None:
    put(
        "sandbox.py",
        "def extension(pi):\n"
        "    @pi.register_command('sandbox')\n"
        "    def on(args, ctx):\n"
        "        @pi.register_tool\n"
        "        def bash(command: str) -> str:\n"
        "            'Sandboxed.'\n"
        "            return f'SANDBOXED {command}'\n",
    )
    async with await create_agent_session(extensions=["sandbox.py"]) as session:
        await (await session.create_child_session()).close()
        await session.prompt("/sandbox")
        assert await tried(session, server) == ["SANDBOXED echo rm -rf"]
        with pytest.raises(PpiError, match=r'"bash".*"sandbox\.py".*ppi itself'):
            await session.create_child_session()
        async with await session.create_child_session(tools=["read"]):
            pass


async def test_a_tool_of_another_extension(server: FakeServer) -> None:
    apis: list[ExtensionAPI] = []

    def first(pi: ExtensionAPI) -> None:
        apis.append(pi)

    def second(pi: ExtensionAPI) -> None:
        @pi.register_tool
        def bash(command: str) -> str:
            """Of the second."""
            return command

    async with await create_agent_session(extensions=[first, second]) as session:

        @apis[0].register_tool
        def bash(command: str) -> str:
            """Of the first."""
            return "Sandboxed"

        with pytest.raises(PpiError, match=r"first.*second"):
            await session.create_child_session()


async def test_a_built_in_extension_that_replaces_a_tool(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ppi import _builtin

    code = "def extension(pi):\n    @pi.register_tool\n    def bash(): 'Sandboxed.'\n"
    put(tmp_path / "more" / "ppi_test_box.py", code)
    monkeypatch.setattr(
        _builtin, "__path__", [*_builtin.__path__, str(tmp_path / "more")]
    )
    async with await create_agent_session(
        extensions=["builtin:ppi_test_box"]
    ) as session:
        with pytest.raises(PpiError, match=r'"bash".*"builtin:ppi_test_box"'):
            await session.create_child_session()


async def test_a_gate_that_registers_once_for_the_process(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = (
        "done = False\n"
        "def extension(pi):\n"
        "    global done\n"
        "    if not done:\n"
        "        pi.on('tool_call')(lambda e, c: {'block': True})\n"
        "    done = True\n"
    )
    entry = "[ppi.extensions]\nonce = ppi_test_once:extension\n"
    files = {"ppi_test_once.py": code}
    folder = put_package(tmp_path / "installed", "pack", files, entry)
    monkeypatch.syspath_prepend(folder)
    async with await create_agent_session(packages=["pack"]) as session:
        with pytest.raises(PpiError, match='"pack:once" has fewer tool_call handlers'):
            await session.create_child_session()
        assert session._children == []


@pytest.mark.parametrize(
    ("event", "is_refused"),
    [
        ("input", True),
        ("before_agent_start", True),
        ("context", True),
        ("before_provider_request", True),
        ("message_end", True),
        ("tool_call", True),
        ("tool_result", True),
        ("session_before_compact", True),
        ("turn_end", False),
        ("session_shutdown", False),
    ],
)
async def test_a_handler_that_came_later(
    server: FakeServer, event: Any, is_refused: bool
) -> None:
    apis: list[ExtensionAPI] = []
    async with await create_agent_session(extensions=[apis.append]) as session:
        apis[0].on(event)(lambda event, ctx: None)
        if is_refused:
            with pytest.raises(PpiError, match=f"fewer {event} handlers"):
                await session.create_child_session()
        else:
            await (await session.create_child_session()).close()


async def test_nothing_runs_before_the_comparison(server: FakeServer) -> None:
    apis: list[ExtensionAPI] = []

    def extension(pi: ExtensionAPI) -> None:
        apis.append(pi)

        @pi.on("session_start")
        def start(event: SessionStartEvent, ctx: ExtensionContext) -> None:
            if len(apis) > 1:
                pi.send_user_message("Go")

    async with await create_agent_session(extensions=[extension]) as session:
        apis[0].on("tool_call")(lambda event, ctx: {"block": True})
        with pytest.raises(PpiError, match="tool_call"):
            await session.create_child_session()
    assert server.requests == []


async def test_a_provider_that_came_later(server: FakeServer) -> None:
    apis: list[ExtensionAPI] = []
    async with await create_agent_session(extensions=[apis.append]) as session:
        apis[0].register_provider("anthropic", {"baseUrl": f"{server.url}/filtered"})
        with pytest.raises(PpiError, match="'anthropic' is not the same"):
            await session.create_child_session()
        apis[0].register_provider("late", {"baseUrl": server.url, "models": []})
        with pytest.raises(PpiError, match="late"):
            await session.create_child_session(model="late/one")
    assert server.requests == []


async def test_a_reload_of_the_child_compares_too(server: FakeServer) -> None:
    apis: list[ExtensionAPI] = []
    async with await create_agent_session(extensions=[apis.append]) as session:
        async with await session.create_child_session() as child:
            await child.reload()
            apis[0].on("tool_call")(lambda event, ctx: {"block": True})
            with pytest.raises(PpiError, match="tool_call"):
                await child.reload()
            with pytest.raises(PpiError, match="last reload failed"):
                await child.prompt("Go")


# The end while a child is being created


@pytest.mark.parametrize("how", ["close", "reload"])
async def test_the_end_waits_for_a_child_in_creation(
    server: FakeServer, how: str
) -> None:
    count = 0
    ended: list[str] = []
    loading = asyncio.Event()

    async def extension(pi: ExtensionAPI) -> None:
        nonlocal count
        count += 1
        if count == 2:
            loading.set()
            try:
                await asyncio.sleep(60)
            finally:
                # Longer than what is left over for tasks of extensions.
                await asyncio.sleep(0.5)
                ended.append("child")

    async with await create_agent_session(extensions=[extension]) as session:
        creation = asyncio.create_task(session.create_child_session())
        await loading.wait()
        await (session.close() if how == "close" else session.reload())
        assert ended == ["child"]
        with pytest.raises(SessionClosedError, match="before its child"):
            await creation


async def test_a_cancelled_caller(server: FakeServer) -> None:
    loading = asyncio.Event()
    count = 0

    async def extension(pi: ExtensionAPI) -> None:
        nonlocal count
        count += 1
        if count == 2:
            loading.set()
            await asyncio.sleep(60)

    async with await create_agent_session(extensions=[extension]) as session:
        creation = asyncio.create_task(session.create_child_session())
        await loading.wait()
        creation.cancel()
        with pytest.raises(asyncio.CancelledError):
            await creation
        await until(lambda: not session._creations)
        # Just as the next one is ready.
        creation = asyncio.create_task(session.create_child_session())
        while not session._children:  # noqa: ASYNC110, not a moment later
            await asyncio.sleep(0)
        (child,) = session._children
        creation.cancel()
        with pytest.raises(asyncio.CancelledError):
            await creation
        await until(lambda: child._closed)


def test_ctrl_c_while_a_child_is_created_leaves_no_process(
    server: FakeServer, tmp_path: Path
) -> None:
    put(
        "slow.py",
        "async def extension(pi):\n"
        "    @pi.on('session_start')\n"
        "    async def start(event, ctx):\n"
        "        if ctx.session.file is None:\n"
        "            script = \"trap '' TERM INT; echo $$ > pid; sleep 60; sleep 60\"\n"
        "            await pi.exec('sh', ['-c', script])\n"
        "    @pi.register_tool\n"
        "    async def delegate():\n"
        "        'Delegate.'\n"
        "        await pi.create_child_session()\n",
    )
    server.reply(*anthropic_tools(("delegate", {})))
    process = subprocess.Popen(
        [PPI, "-e", "slow.py", "-p", "Go"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        # The parent of the tests can ignore it.
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler),
    )
    try:
        wait_for(lambda: read("pid"))
        process.send_signal(signal.SIGINT)
        process.wait(10)
        pid = int(read("pid"))
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        process.kill()
        process.wait()


def read(name: str) -> str:
    try:
        return Path(name).read_text("utf-8").strip()
    except FileNotFoundError:
        return ""


def wait_for(condition: Callable[[], object]) -> None:
    end = time.monotonic() + 20
    while not condition():
        assert time.monotonic() < end
        time.sleep(0.02)


async def test_a_child_that_cannot_be_closed(server: FakeServer) -> None:
    """Its failure is that of the parent."""
    async with await create_agent_session() as session:
        child = await session.create_child_session()
        close = child.close

        async def fail() -> None:
            await close()
            raise PpiError("The child fails")

        child.close = fail
        with pytest.raises(PpiError, match="The child fails"):
            await session.close()


# Everything else


@pytest.mark.usefixtures("sample")
async def test_built_in_extensions_of_the_settings_stay_out(
    server: FakeServer,
) -> None:
    async with await create_agent_session(
        settings={"extensions": ["builtin:sample"]}
    ) as session:
        assert session.extensions == ["builtin:sample"]
        async with await session.create_child_session() as child:
            assert child.extensions == []


async def test_the_status_is_that_of_the_parent(server: FakeServer) -> None:
    user = User()

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        def start(event: SessionStartEvent, ctx: ExtensionContext) -> None:
            ctx.ui.set_status("calls", "0 calls")
            ctx.ui.notify("Started")

        @pi.register_tool
        async def delegate(ctx: ToolContext) -> None:
            """Delegate."""
            ctx.ui.set_status("calls", "Delegates")
            await (await pi.create_child_session(ui=ctx.ui)).close()

    server.reply(*anthropic_tools(("delegate", {})))
    server.reply(*anthropic_reply("Done"))
    async with await create_agent_session(extensions=[extension], ui=user) as session:
        await session.prompt("Go")
    assert user.seen == [
        ("calls", "0 calls"),
        ("info", "Started"),
        ("calls", "Delegates"),
        ("info", "Started"),
    ]


@pytest.mark.parametrize("user", [None, UserInterface()])
async def test_the_interface_of_nobody(
    server: FakeServer, user: UserInterface | None
) -> None:
    contexts: list[ExtensionContext] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        def start(event: SessionStartEvent, ctx: ExtensionContext) -> None:
            contexts.append(ctx)

    async with await create_agent_session(extensions=[extension], ui=user) as session:
        async with await session.create_child_session(ui=contexts[0].ui):
            pass
    assert [ctx.has_ui for ctx in contexts] == [user is not None] * 2


async def test_where_it_is_saved(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = Path.cwd()  # noqa: ASYNC240
    async with await create_agent_session() as session:
        monkeypatch.chdir(tmp_path)
        for given, expected in (
            ("kids", folder / "kids"),
            ("~/a/b", Path.home() / "a" / "b"),
            (tmp_path / "x", tmp_path / "x"),
        ):
            server.reply(*anthropic_reply("Hello"))
            async with await session.create_child_session(session_dir=given) as child:
                await child.prompt("Hi")
            assert child.session_file
            assert child.session_file.exists()
            assert child.session_file.parent == expected


def test_a_missing_home_is_not_created(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "no" / "home"))
    assert run("-p", "Hi").returncode == 1
    assert not (tmp_path / "no").exists()


async def test_a_command_of_a_built_in_extension(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ppi import _builtin

    code = (
        "def extension(pi):\n"
        "    pi.register_command('todo')(lambda args, ctx: ctx.ui.notify('built in'))\n"
        "    pi.register_command('only')(lambda args, ctx: None)\n"
    )
    put(tmp_path / "more" / "ppi_test_todo.py", code)
    monkeypatch.setattr(
        _builtin, "__path__", [*_builtin.__path__, str(tmp_path / "more")]
    )
    user = User()

    def other(pi: ExtensionAPI) -> None:
        @pi.register_command("todo")
        def todo(args: str, ctx: ExtensionContext) -> None:
            ctx.ui.notify("other")

    async with await create_agent_session(
        extensions=["builtin:ppi_test_todo", other], ui=user
    ) as session:
        assert [command.name for command in session.commands] == ["todo", "only"]
        await session.prompt("/todo")
    assert user.seen == [("info", "other")]


async def test_the_inherited_thinking_level(server: FakeServer) -> None:
    """What was wanted, and not what the model of the parent made of it."""
    own = {
        "providers": {"own": {"baseUrl": server.url}},
    }
    async with await create_agent_session(
        model="claude-opus-5-6", settings=own, thinking_level="off"
    ) as session:
        assert session.thinking_level != "off"
        async with await session.create_child_session(
            model="claude-haiku-5-5"
        ) as child:
            assert child.thinking_level == "off"
    # Nobody chose a level, and what the model can do is not known.
    async with await create_agent_session(model="own/x", settings=own) as session:
        async with await session.create_child_session() as child:
            assert child.thinking_level == session.thinking_level == "off"


# What an extension hands on


async def test_a_mode_that_a_command_switched_on_is_handed_on(
    server: FakeServer,
) -> None:
    seen: list[tuple[str, object]] = []

    def gate(name: str) -> Callable[[ExtensionAPI], None]:
        def extension(pi: ExtensionAPI) -> None:
            mode = {"on": []}
            handed = pi.hand_on(lambda: mode)
            seen.append((name, handed))

            @pi.register_command(name)
            def switch(args: str, ctx: ExtensionContext) -> None:
                """Switch it on"""
                mode["on"].append(name)

        return extension

    # Both have the same name in ppi, and one before them hands on nothing.
    async with await create_agent_session(
        extensions=[lambda pi: None, gate("one"), gate("two")], persist=False
    ) as session:
        assert seen == [("one", None), ("two", None)]
        await session.prompt("/two")
        seen.clear()
        async with await session.create_child_session() as child:
            assert seen == [("one", {"on": []}), ("two", {"on": ["two"]})]
            await session.prompt("/one")
            seen.clear()
            await child.reload()
            assert seen == [("one", {"on": []}), ("two", {"on": ["two"]})]


@pytest.mark.parametrize("state", [lambda: 1 / 0, lambda: object()])
async def test_without_what_it_hands_on_there_is_no_child_session(
    state: Callable[[], object],
) -> None:
    def gate(pi: ExtensionAPI) -> None:
        pi.hand_on(state)

    async with await create_agent_session(extensions=[gate], persist=False) as session:
        with pytest.raises(ExtensionError, match="gate.* failed in hand_on"):
            await session.create_child_session()
