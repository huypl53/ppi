"""Built-in extensions are off until the user turns them on, and child sessions."""

import ast
import asyncio
import json
import re
import sys
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path
from typing import Any

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply, anthropic_tools
from test_cli import run
from test_extension_events import until
from test_extension_ui import User
from test_interactive import opened
from wheels import put_package

import ppi
from ppi import (
    AgentSession,
    ExtensionAPI,
    ExtensionContext,
    ExtensionError,
    PpiError,
    SessionBusyError,
    SessionClosedError,
    SessionStartEvent,
    SettingsError,
    ToolContext,
    create_agent_session,
    list_sessions,
    save_project_trust,
    session_info,
)

SAMPLES = Path(__file__).parent / "builtin"
SHIPPED = Path(ppi.__file__).parent / "_builtin"
MODULE = "ppi._builtin.sample"
IMPORTED = "The sample is imported"
ON = {"extensions": ["builtin:sample"]}


@pytest.fixture
def sample(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Adds `builtin:sample` to those that ship, here and in each `ppi` process."""
    from ppi import _builtin

    monkeypatch.setattr(_builtin, "__path__", [*_builtin.__path__, str(SAMPLES)])
    site = put(
        tmp_path / "site" / "sitecustomize.py",
        f"from ppi import _builtin\n_builtin.__path__.append({str(SAMPLES)!r})\n",
    )
    monkeypatch.setenv("PYTHONPATH", str(site.parent))
    yield
    sys.modules.pop(MODULE, None)


def put(path: Path | str, content: object) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = content if isinstance(content, str) else json.dumps(content)
    path.write_text(text, encoding="utf-8")
    return path


def settings() -> Path:
    return Path.home() / ".ppi" / "settings.json"


def tool_names(server: FakeServer, index: int = -1) -> list[str]:
    return [tool["name"] for tool in server.requests[index].body["tools"]]


def entries(path: Path | None) -> list[dict[str, Any]]:
    assert path
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


# On and off


@pytest.mark.usefixtures("sample")
def test_one_that_is_off_leaves_no_trace(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    for _ in range(4):
        server.reply(*anthropic_reply("Hello"))
    off = run("-p", "Hi")
    on = run("-p", "Hi", "-e", "builtin:sample")
    put(settings(), ON)
    by_settings = run("-p", "Hi")
    settings().unlink()
    monkeypatch.delenv("PYTHONPATH")
    without = run("-p", "Hi")
    for result in (off, on, by_settings, without):
        assert (result.returncode, result.stdout) == (0, "Hello\n")
    assert off.stderr == without.stderr == ""
    assert IMPORTED in on.stderr
    assert IMPORTED in by_settings.stderr
    bodies = [request.raw for request in server.requests]
    assert bodies[0] == bodies[3]
    assert bodies[1] == bodies[2]
    assert b"delegate" not in bodies[0]
    assert b"Hand over a task" in bodies[1]


@pytest.mark.usefixtures("sample")
async def test_a_reload_applies_the_settings(server: FakeServer) -> None:
    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))
    server.reply(*anthropic_reply("Three"))
    async with await create_agent_session(discover=True) as session:
        assert session.extensions == []
        assert MODULE not in sys.modules
        await session.prompt("Hi")
        put(settings(), ON)
        await session.reload()
        assert session.extensions == ["builtin:sample"]
        await session.prompt("Hi")
        put(settings(), {})
        await session.reload()
        assert session.extensions == []
        await session.prompt("Hi")
    names = [tool_names(server, index) for index in range(3)]
    assert names[0] == names[2] == [name for name in names[1] if name != "delegate"]


@pytest.mark.usefixtures("sample")
def test_reload_in_a_conversation(server: FakeServer) -> None:
    with opened() as window:
        put(settings(), ON)
        window.send("/reload")
        window.wait("builtin:sample")
        window.wait_until_idle()


@pytest.mark.usefixtures("sample")
async def test_it_loads_once_and_after_all_others(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = (
        "def extension(pi):\n"
        "    @pi.register_tool\n"
        "    def delegate(): 'Of the package.'\n"
    )
    entry = "[ppi.extensions]\nother = ppi_test_other:extension\n"
    files = {"ppi_test_other.py": code}
    folder = put_package(tmp_path / "installed", "pack", files, entry)
    monkeypatch.syspath_prepend(folder)
    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session(
        extensions=["builtin:sample"], settings=ON, packages=["pack"]
    ) as session:
        assert session.extensions == ["pack:other", "builtin:sample"]
        await session.prompt("Hi")
    (tool,) = (t for t in server.requests[0].body["tools"] if t["name"] == "delegate")
    assert tool["description"] == "Of the package."
    assert b"Hand over a task" not in server.requests[0].raw


@pytest.mark.usefixtures("sample")
@pytest.mark.parametrize("name", ["smaple", "", "_private", "sample.x", "../sample"])
def test_unknown_name(server: FakeServer, name: str) -> None:
    result = run("-p", "Hi", "-e", f"builtin:{name}")
    assert (result.returncode, result.stdout) == (1, "")
    assert f"named 'builtin:{name}'" in result.stderr
    assert "builtin:sample" in result.stderr
    put(settings(), {"extensions": [f"builtin:{name}"]})
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert str(settings()) in result.stderr
    assert f"named 'builtin:{name}'" in result.stderr
    assert "builtin:sample" in result.stderr
    assert server.requests == []


def test_the_sample_does_not_ship(server: FakeServer) -> None:
    result = run("-p", "Hi", "-e", "builtin:sample")
    assert result.returncode == 1
    assert "sample" not in result.stderr.partition("Choose from:")[2]
    assert not (SHIPPED / "sample.py").exists()


def test_the_list_of_those_that_ship(server: FakeServer) -> None:
    result = run("-p", "Hi", "-e", "builtin:nope")
    names = [
        f"builtin:{path.stem}"
        for path in sorted(SHIPPED.iterdir())
        if not path.name.startswith(("_", "."))
    ]
    listed = result.stderr.partition("Choose from: ")[2].strip()
    assert listed == f"{', '.join(names) or '(none)'}."


@pytest.mark.usefixtures("sample")
def test_a_name_with_an_underscore_is_no_extension(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ppi import _builtin
    from ppi._local import builtin_extension

    put(tmp_path / "more" / "_shared.py", "def extension(pi): pass")
    monkeypatch.setattr(
        _builtin, "__path__", [*_builtin.__path__, str(tmp_path / "more")]
    )
    with pytest.raises(PpiError, match="Choose from: .*builtin:sample") as caught:
        builtin_extension("builtin:_shared")
    assert "_shared" not in str(caught.value).partition("Choose from:")[2]


@pytest.mark.usefixtures("sample")
async def test_a_mistake_in_the_settings_changes_nothing_at_a_reload(
    server: FakeServer,
) -> None:
    put(settings(), ON)
    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session(discover=True) as session:
        put(settings(), {"extensions": ["builtin:other"]})
        with pytest.raises(SettingsError, match="Choose from: .*builtin:sample"):
            await session.reload()
        assert session.extensions == ["builtin:sample"]
        await session.prompt("Hi")


@pytest.mark.parametrize("value", ["builtin:sample", ["sample"], ["x.py"], [1], {}])
async def test_settings_of_the_wrong_form(server: FakeServer, value: object) -> None:
    with pytest.raises(SettingsError, match="extensions"):
        await create_agent_session(settings={"extensions": value})


@pytest.mark.usefixtures("sample")
def test_a_project_turns_one_on_only_after_trust(server: FakeServer) -> None:
    put(".ppi/settings.json", ON)
    server.reply(*anthropic_reply("Hello"))
    result = run("-p", "Hi")
    assert result.returncode == 0
    assert "is not trusted" in result.stderr
    assert IMPORTED not in result.stderr
    assert "delegate" not in tool_names(server)
    save_project_trust(".", True)
    server.reply(*anthropic_reply("Hello"))
    result = run("-p", "Hi")
    assert result.returncode == 0
    assert IMPORTED in result.stderr
    assert "delegate" in tool_names(server)


@pytest.mark.usefixtures("sample")
def test_flags_and_help(server: FakeServer) -> None:
    assert "--shout" not in run("--help").stdout
    assert "--shout" in run("--help", "-e", "builtin:sample").stdout
    result = run("--help", "-e", "builtin:typo")
    assert "builtin:sample" in result.stderr
    assert (result.returncode, "usage:" in result.stdout) == (0, True)
    put(settings(), ON)
    assert "--shout" in run("--help").stdout
    server.reply(*anthropic_reply("Hello"))
    assert run("--shout", "-p", "Hi").stdout == "Hello\n"
    put("flags.py", "def extension(pi): pi.register_flag('loud')")
    put(settings(), "damaged")
    result = run("--help", "-e", "flags.py")
    assert result.returncode == 0
    assert "--loud" in result.stdout
    assert str(settings()) in result.stderr


# Only the public API


def private_uses(source: str, package: str = "ppi._builtin.mine") -> list[str]:
    """What the code of a built-in extension uses of ppi that is not public.

    It finds what somebody writes by habit or for convenience. It cannot find everything:
    code can put a name together, or reach a module through `__globals__`.
    """
    found: list[str] = []
    nodes = list(ast.walk(ast.parse(source)))
    ours = {"ppi"}
    """The names of the package in this code."""
    for node in nodes:
        if isinstance(node, ast.Import):
            ours |= {a.asname for a in node.names if a.name == "ppi" and a.asname}
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Name):
            if node.value.id in ours:
                ours |= {name.id for name in node.targets if isinstance(name, ast.Name)}

    def add_attribute(owner: ast.expr, attribute: str) -> None:
        name = owner.id if isinstance(owner, ast.Name) else ""
        is_private = attribute.startswith("_") and not attribute.endswith("__")
        is_unknown = name in ours and attribute not in ppi.__all__
        if is_unknown or (is_private and name not in ("self", "cls")):
            found.append(f"{name}.{attribute}")

    def is_own(module: str) -> bool:
        """Its own helpers are no part of ppi. Those of all begin with an underscore.

        A single file has no others.
        """
        root = ".".join(package.split(".")[:3])
        is_mine = root != "ppi._builtin" and module.startswith(f"{root}.")
        return is_mine or module.startswith("ppi._builtin._")

    for node in nodes:
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
            found += [name for name in names if is_ours(name) and name != "ppi"]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = resolve_name("." * node.level + module, package)
            for alias in node.names:
                is_public = module == "ppi" and alias.name in ppi.__all__
                name = f"{module}.{alias.name}"
                if is_ours(module) and not (is_own(name) or is_public):
                    found.append(name)
        elif isinstance(node, ast.Attribute):
            add_attribute(node.value, node.attr)
        elif isinstance(node, ast.Call):
            match node.args:
                case [owner, ast.Constant(value=str(attribute)), *_] if isinstance(
                    node.func, ast.Name
                ) and node.func.id in ("getattr", "setattr", "hasattr"):
                    add_attribute(owner, attribute)
                case [ast.Constant(value=str(name)), ast.Constant(value=str(anchor))]:
                    # `importlib.import_module` with a relative name.
                    if name.startswith(".") and is_ours(anchor):
                        found.append(resolve_name(name, anchor))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # For `importlib`, `sys.modules` and the like.
            if re.match(r"ppi(_launcher|\.(_|cli|interactive))", node.value):
                found.append(node.value)
    return found


def is_ours(module: str) -> bool:
    return module.partition(".")[0] in ("ppi", "ppi_launcher")


@pytest.mark.parametrize(
    "source",
    [
        "import ppi._session",
        "import ppi._session as session",
        "import json, ppi.cli",
        "import ppi_launcher",
        "from ppi import _session",
        "from ppi import ExtensionAPI, cli",
        "from ppi import *",
        "from ppi._session import AgentSession",
        "from ppi.interactive import Dialogs",
        "from ppi_launcher._managed import installed_packages",
        "from ... import _session",
        "from ..._session import AgentSession",
        "def extension(pi):\n    from ppi import _session",
        "def extension(pi):\n    def tool():\n        import ppi._x",
        "if TYPE_CHECKING:\n    from ppi._types import Usage",
        "import ppi\nppi._session.create_agent_session",
        "import ppi\nppi.cli",
        "import importlib\nimportlib.import_module('ppi._session')",
        "import sys\nsys.modules['ppi._session']",
        "def extension(pi):\n    pi._host",
        "def extension(pi):\n    pi.events._api",
        "import ppi as p\np.cli",
        "import ppi\nx = ppi\nx.interactive",
        "import ppi\ngetattr(ppi, 'cli')",
        "getattr(pi, '_host')",
        "import importlib\nimportlib.import_module('._session', 'ppi')",
        "from ppi._builtin import todo",
        "from ppi._builtin.other import x",
        "from ..other import x",
    ],
)
def test_private_uses_are_found(source: str) -> None:
    assert private_uses(source)


@pytest.mark.parametrize(
    "source",
    [
        "import ppi\nppi.ExtensionAPI",
        "import ppi as p\np.ExtensionAPI",
        "getattr(event, 'input', None)",
        "from .._shared import thing",
        "from ppi import ExtensionAPI, load_settings",
        "from . import helper",
        "from .helper import thing",
        "import json\nfrom pathlib import Path",
        "class A:\n    def f(self): return self._x",
        "'ppi.audit'\n'~/.ppi/agents'",
    ],
)
def test_public_uses_are_not(source: str) -> None:
    assert private_uses(source) == []


def test_a_single_file_may_not_import_another_one() -> None:
    assert private_uses("from .other import x", "ppi._builtin")
    assert not private_uses("from ._shared import x", "ppi._builtin")


@pytest.mark.parametrize("folder", [SHIPPED, SAMPLES], ids=["shipped", "sample"])
def test_built_in_extensions_use_only_the_public_api(folder: Path) -> None:
    files = list(folder.rglob("*.py"))
    assert files
    for file in files:
        package = ".".join(("ppi", "_builtin", *file.relative_to(folder).parent.parts))
        assert private_uses(file.read_text("utf-8"), package) == [], file


# Trust


@pytest.mark.parametrize("trust", [True, False, None])
async def test_an_extension_can_tell_whether_the_project_is_trusted(
    server: FakeServer, trust: bool | None
) -> None:
    put(".ppi/extensions/a.py", "def extension(pi): pass")
    seen = []
    answers = [trust, not trust]

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        def start(event: SessionStartEvent, ctx: ExtensionContext) -> None:
            seen.append(ctx.is_project_trusted)

    async with await create_agent_session(
        extensions=[extension],
        discover=True,
        trust_project=lambda _: answers.pop(0),
    ) as session:
        await (await session.create_child_session()).close()
        await session.reload()
    assert seen == [trust is True, trust is True, trust is not True]
    async with await create_agent_session(extensions=[extension]):
        assert seen[-1] is False


# Child sessions

GATE = """
def extension(pi):
    pi.register_flag("allow", type=str)
    calls = []

    @pi.on("tool_call")
    async def gate(event, ctx):
        calls.append(event["toolName"])
        if "rm -rf" in event["input"].get("command", ""):
            answer = await ctx.ui.confirm("Allow it?") if ctx.has_ui else None
            if not answer:
                reason = f"Blocked: {len(calls)} {pi.get_flag('allow')} {answer}"
                return {"block": True, "reason": reason}
"""


def results(session: AgentSession) -> list[str]:
    return [
        message["content"][0]["text"]
        for message in session.messages
        if message["role"] == "toolResult" and message["content"][0]["type"] == "text"
    ]


@pytest.mark.usefixtures("sample")
def test_a_built_in_extension_delegates(server: FakeServer) -> None:
    put("gate.py", GATE)
    server.reply(*anthropic_tools(("delegate", {"task": "Clean up"})))
    server.reply(*anthropic_tools(("bash", {"command": "rm -rf x"})))
    server.reply(*anthropic_reply("I may not"))
    server.reply(*anthropic_reply("Done"))
    args = ("-e", "builtin:sample", "-e", "gate.py", "--allow", "little", "--shout")
    result = run(*args, "--thinking", "high", "-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n")
    (parent,) = (Path.home() / ".ppi" / "sessions").glob("*/*.jsonl")
    (child,) = (Path.home() / ".ppi" / "sessions").glob("*/*/*.jsonl")
    assert child.parent == parent.with_suffix("")
    assert child.stat().st_mode & 0o777 == 0o600
    assert child.parent.stat().st_mode & 0o777 == 0o700
    # Each names the other, and only the parent can be resumed by accident.
    header, *rest = entries(child)
    assert header["parentSession"] == str(parent)
    (link,) = (e for e in entries(parent) if e.get("customType") == "sample")
    assert link["data"] == {"id": header["id"], "file": str(child)}
    assert [info.path for info in list_sessions()] == [parent]
    assert list(session_info(child).user_messages.values()) == ["CLEAN UP"]
    levels = [e["thinkingLevel"] for e in rest if e["type"] == "thinking_level_change"]
    assert levels == ["high"]
    # The gate is a new instance, with the same flags and without a user.
    assert "Blocked: 1 little None" in child.read_text("utf-8")
    assert "delegate" in tool_names(server, 0)
    assert "delegate" not in tool_names(server, 1)
    assert "Go" not in json.dumps(server.requests[1].body["messages"])
    server.reply(*anthropic_reply("More"))
    assert run("--session", str(child), "-p", "And now?").stdout == "More\n"


async def test_the_user_of_the_parent_can_answer(server: FakeServer) -> None:
    put("gate.py", GATE)
    user = User(True)
    contexts: list[ExtensionContext] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        def start(event: SessionStartEvent, ctx: ExtensionContext) -> None:
            contexts.append(ctx)

    server.reply(*anthropic_tools(("bash", {"command": "echo rm -rf"})))
    server.reply(*anthropic_reply("Done"))
    async with await create_agent_session(
        extensions=["gate.py", extension], ui=user, persist=False
    ) as session:
        async with await session.create_child_session(ui=contexts[0].ui) as child:
            await child.prompt("Go")
            assert results(child) == ["rm -rf\n"]
            assert child.session_file is None
            assert "parentSession" not in child.header
    assert user.seen == [("Allow it?", "")]
    assert not (Path.home() / ".ppi").exists()


async def test_one_that_did_not_load_in_the_parent_prevents_it(
    server: FakeServer,
) -> None:
    gate = put("gate.py", "raise ValueError('oops')")
    async with await create_agent_session(
        extensions=["gate.py"], on_extension_error=lambda _: None
    ) as session:
        # Also if it would load by now: the parent has never run that code.
        for code in ("raise ValueError('new')", GATE):
            with pytest.raises(PpiError, match=r"(?s)oops.*/reload"):
                await session.create_child_session()
            put(gate, code)
        await session.reload()
        await (await session.create_child_session()).close()


async def test_later_failures_are_reported_to_the_parent(server: FakeServer) -> None:
    put("bad.py", "def extension(pi):\n    @pi.on('input')\n    def f(e, c): 1 / 0\n")
    errors: list[ExtensionError] = []
    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session(
        extensions=["bad.py"], on_extension_error=errors.append
    ) as session:
        async with await session.create_child_session() as child:
            await child.prompt("Hi")
    assert [error.event for error in errors] == ["input"]


async def test_tools_can_only_be_fewer(server: FakeServer) -> None:
    apis: list[ExtensionAPI] = []

    def extension(pi: ExtensionAPI) -> None:
        apis.append(pi)

        @pi.on("session_start")
        def start(event: SessionStartEvent, ctx: ExtensionContext) -> None:
            pi.set_active_tools(["read", "bash", "edit", "write"])

    server.reply(*anthropic_reply("Hello"))
    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session(
        extensions=[extension], tools=["read", "bash", "edit"]
    ) as session:
        apis[0].set_active_tools(["read", "bash"])
        for tools in (["edit"], ["read", "nonsense"]):
            with pytest.raises(PpiError, match="Choose from: read, bash"):
                await session.create_child_session(tools=tools)
        with pytest.raises(TypeError, match="list"):
            await session.create_child_session(tools="read")
        for tools in (None, ["read"]):
            async with await session.create_child_session(tools=tools) as child:
                await child.prompt("Hi")
    assert [tool_names(server, index) for index in (0, 1)] == [
        ["read", "bash"],
        ["read"],
    ]


async def test_a_tool_that_came_later_may_be_missing(server: FakeServer) -> None:
    apis: list[ExtensionAPI] = []
    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session(extensions=[apis.append]) as session:

        @apis[0].register_tool
        def late() -> None:
            """Late."""

        async with await session.create_child_session(tools=["read", "late"]) as child:
            await child.prompt("Hi")
    assert tool_names(server) == ["read"]


async def test_model_level_and_prompt(server: FakeServer) -> None:
    for _ in range(2):
        server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session(
        model="claude-haiku-5-5", thinking_level="high"
    ) as session:
        async with await session.create_child_session() as child:
            assert (child.model, child.thinking_level) == (session.model, "high")
        async with await session.create_child_session(
            model="claude-opus-5-6",
            thinking_level="low",
            append_system_prompt="You explore.",
        ) as child:
            assert (child.model.id, child.thinking_level) == ("claude-opus-5-6", "low")
            await child.prompt("Hi")
        await session.prompt("Hi")
        with pytest.raises(PpiError, match="nonsense"):
            await session.create_child_session(model="nonsense")
    assert b"You explore." in server.requests[0].raw
    assert b"You explore." not in server.requests[1].raw


async def test_children_of_children(server: FakeServer) -> None:
    apis: list[ExtensionAPI] = []
    async with await create_agent_session(extensions=[apis.append]) as session:
        async with await session.create_child_session() as child:
            for owner in (child, apis[1]):
                with pytest.raises(PpiError, match="cannot have a child"):
                    await owner.create_child_session()


@pytest.mark.parametrize("how", ["close", "reload"])
async def test_the_end_of_the_parent_ends_its_children(
    server: FakeServer, how: str
) -> None:
    ended: list[str] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_shutdown")
        def stop(event: object, ctx: ExtensionContext) -> None:
            ended.append(ctx.session.id)

    server.reply(*anthropic_tools(("bash", {"command": "touch began; sleep 60"})))
    session = await create_agent_session(extensions=[extension])
    child = await session.create_child_session(session_dir="children")
    prompt = asyncio.create_task(child.prompt("Go"))
    await until(Path("began").exists)
    async with asyncio.timeout(5):
        await (session.close() if how == "close" else session.reload())
    with pytest.raises(SessionClosedError):
        await prompt
    assert ended == [session.header["id"], child.header["id"]]
    assert child.session_file
    assert child.session_file.parent == Path("children").absolute()  # noqa: ASYNC240
    assert entries(child.session_file)[-1]["message"]["stopReason"] == "aborted"
    await session.close()
    with pytest.raises(SessionClosedError):
        await session.create_child_session()


async def test_none_after_a_failed_reload(server: FakeServer) -> None:
    gate = put("gate.py", GATE)

    def fail(error: ExtensionError) -> None:
        raise error

    errors: list[Exception] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        async def start(event: SessionStartEvent, ctx: ExtensionContext) -> None:
            if event["reason"] == "reload":
                try:
                    await pi.create_child_session()
                except PpiError as error:
                    errors.append(error)

    async with await create_agent_session(
        extensions=[extension, "gate.py"], on_extension_error=fail
    ) as session:
        await session.reload()
        assert isinstance(errors[0], SessionBusyError)
        put(gate, "raise ValueError")
        with pytest.raises(PpiError):
            await session.reload()
        with pytest.raises(PpiError, match="last reload failed"):
            await session.create_child_session()


async def test_interrupting_a_tool_can_stop_its_child(server: FakeServer) -> None:
    """The recipe of docs/reference/child-sessions.md."""
    children: list[AgentSession] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def delegate(task: str, ctx: ToolContext) -> str:
            """Delegate."""
            async with await pi.create_child_session() as child:
                children.append(child)
                work = asyncio.create_task(child.prompt(task))
                stop = asyncio.create_task(ctx.signal.wait())
                await asyncio.wait([work, stop], return_when=asyncio.FIRST_COMPLETED)
                stop.cancel()
                await child.abort()
                await work
                return child.last_assistant_text or ""

    barrier = Barrier()
    server.reply(*anthropic_tools(("delegate", {"task": "Look"})))
    server.reply(*anthropic_reply("Half", barrier, "way"))
    async with await create_agent_session(extensions=[extension]) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await until(barrier.reached.is_set)
        await session.abort()
        await prompt
        last = children[0].messages[-1]
        assert last["role"] == "assistant"
        assert last["stopReason"] == "aborted"
