"""What the files of a parent and its child session record about each other."""

import asyncio
import hashlib
from collections.abc import AsyncIterator, Callable
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply, anthropic_tools
from test_audit import SECRET, User, audit, story
from test_builtin import SAMPLES, sample  # noqa: F401, a fixture
from test_extension_events import until
from test_sessions import read_all

from ppi import (
    AgentSession,
    ExtensionAPI,
    ExtensionContext,
    ToolCallDecision,
    ToolCallEvent,
    ToolContext,
    ToolResultEvent,
    UserInterface,
    create_agent_session,
)

GATE = "test_child_audit.gate"


class Named(UserInterface):
    """Says who asks, as the sub-agents will."""

    def __init__(self, user: UserInterface) -> None:
        self.user = user

    async def confirm(self, title: str, message: str = "") -> bool | None:
        return await self.user.confirm(f"explorer: {title}", message)


def gate(pi: ExtensionAPI) -> None:
    @pi.on("tool_call")
    async def check(
        event: ToolCallEvent, ctx: ExtensionContext
    ) -> ToolCallDecision | None:
        if event["toolName"] != "bash":
            return None
        if await ctx.ui.confirm("Run it?", event["input"]["command"]) is True:
            return None
        return {"block": True, "reason": "Not approved"}


class Delegate:
    """An extension whose tool runs a child, and stops it when it is interrupted."""

    def __init__(self) -> None:
        self.children: list[AgentSession] = []
        self.is_reached: Callable[[], object] = lambda: True
        """What the tool waits for before it stops the child."""

    def __call__(self, pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def delegate(ctx: ToolContext) -> str:
            """Delegate."""
            async with await pi.create_child_session(
                session_dir="children", ui=Named(ctx.ui)
            ) as child:
                self.children.append(child)
                work = asyncio.create_task(child.prompt("Look"))
                stop = asyncio.create_task(ctx.signal.wait())
                await asyncio.wait([work, stop], return_when=asyncio.FIRST_COMPLETED)
                stop.cancel()
                await until(self.is_reached)
                await child.abort()
                await work
                return child.last_assistant_text or ""

    @property
    def child(self) -> AgentSession:
        (child,) = self.children
        return child


@pytest.fixture
async def tool() -> AsyncIterator[Delegate]:
    yield Delegate()


def scripted(server: FakeServer) -> None:
    server.reply(*anthropic_tools(("delegate", {}), first_id=7))
    server.reply(*anthropic_tools(("bash", {"command": "touch ran"})))


async def test_dialog_through_the_parent_is_recorded_once(
    server: FakeServer, tool: Delegate
) -> None:
    scripted(server)
    server.reply(*anthropic_reply("Looked"))
    server.reply(*anthropic_reply("Done"))
    async with await create_agent_session(
        extensions=[gate, tool], ui=User(True)
    ) as session:
        await session.prompt("Go")
        assert audit(session) == []
        assert audit(tool.child) == [
            {
                "kind": "dialog",
                "extension": GATE,
                "event": "tool_call",
                "toolCallId": "toolu_0",
                "toolName": "bash",
                "dialog": "confirm",
                "title": "Run it?",
                "message": "touch ran",
                "outcome": "answered",
                "answer": True,
            }
        ]
    assert Path("ran").exists()  # noqa: ASYNC240


async def test_what_the_child_does_not_quote_is_not_in_the_parent(
    server: FakeServer, tool: Delegate
) -> None:
    def redact(pi: ExtensionAPI) -> None:
        @pi.on("tool_result")
        async def ask(event: ToolResultEvent, ctx: ExtensionContext) -> None:
            if event["toolName"] == "read":
                await ctx.ui.confirm(f"Take out {SECRET}?")

    server.reply(*anthropic_tools(("delegate", {})))
    server.reply(*anthropic_tools(("read", {"path": "nothing"})))
    server.reply(*anthropic_reply("Looked"))
    server.reply(*anthropic_reply("Done"))
    async with await create_agent_session(
        extensions=[redact, tool], ui=User(False)
    ) as session:
        await session.prompt("Go")
        (entry,) = audit(tool.child)
        assert (entry["answer"], entry["isTextOmitted"]) == (False, True)
        for file in (session.session_file, tool.child.session_file):
            assert file
            assert SECRET not in file.read_text("utf-8")


@pytest.mark.parametrize("answer", [None, "no_user"])
async def test_outcome_comes_from_the_parent(
    server: FakeServer, tool: Delegate, answer: str | None
) -> None:
    scripted(server)
    server.reply(*anthropic_reply("Looked"))
    server.reply(*anthropic_reply("Done"))
    async with await create_agent_session(
        extensions=[gate, tool], ui=None if answer else User(None)
    ) as session:
        await session.prompt("Go")
        assert audit(session) == []
        kinds = [(e["kind"], e.get("outcome")) for e in audit(tool.child)]
        assert kinds == [("dialog", answer or "dismissed"), ("tool_blocked", None)]


@pytest.mark.parametrize("how", ["abort", "cancel", "close"])
async def test_interrupt_while_the_child_waits_for_an_answer(
    server: FakeServer, tool: Delegate, how: str
) -> None:
    scripted(server)
    user = User(True, waits=True)
    session = await create_agent_session(extensions=[gate, tool], ui=user)
    prompt = asyncio.create_task(session.prompt("Go"))
    await user.asked.wait()
    if how == "abort":
        await session.abort()
    elif how == "cancel":
        prompt.cancel()
    else:
        await session.close()
    await asyncio.wait([prompt])
    await session.close()
    assert not Path("ran").exists()  # noqa: ASYNC240
    # Nothing more was sent, neither by the child nor by the parent.
    assert len(server.requests) == 2
    assert story(session)[:4] == ["user", "assistant", "run_aborted", "toolResult"]
    assert audit(session) == [{"kind": "run_aborted"}]
    assert story(tool.child)[:6] == [
        *("user", "assistant", "run_aborted", "dialog", "tool_blocked", "toolResult")
    ]
    stopped, dialog, _ = audit(tool.child)
    assert stopped == {"kind": "run_aborted", "by": "parent"}
    assert (dialog["outcome"], dialog["toolCallId"]) == ("ended", "toolu_0")


async def test_child_that_is_stopped_late_tells_what_happened_until_then(
    server: FakeServer, tool: Delegate
) -> None:
    scripted(server)
    barrier = Barrier()
    server.reply(*anthropic_reply("Half", barrier, "way"))
    tool.is_reached = barrier.reached.is_set
    user = User(True, waits=True)
    async with await create_agent_session(extensions=[gate, tool], ui=user) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await user.asked.wait()
        await session.abort()
        await prompt
        assert audit(session) == [{"kind": "run_aborted"}]
    # The interrupt of the parent closed the dialog, and nobody has dismissed it.
    assert audit(tool.child)[0]["outcome"] == "ended"
    assert story(tool.child) == [
        *("user", "assistant", "dialog", "tool_blocked", "toolResult"),
        *("run_aborted", "assistant"),
    ]


@pytest.mark.parametrize("how", ["tool", "parent", "application", "itself"])
async def test_who_stopped_the_child(server: FakeServer, how: str) -> None:
    contexts: list[ExtensionContext] = []
    children: list[AgentSession] = []
    barrier = Barrier()

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("turn_start")
        def keep(event: object, ctx: ExtensionContext) -> None:
            contexts.append(ctx)
            if how == "itself" and children:
                ctx.abort()

        @pi.register_tool
        async def stop() -> None:
            """Stop the child."""
            await children[0].abort()

    session = await create_agent_session(extensions=[extension])
    child = await session.create_child_session(session_dir="children")
    children.append(child)
    server.reply(*anthropic_reply("Half", barrier, "way"))
    work = asyncio.create_task(child.prompt("Look"))
    if how != "itself":
        await until(barrier.reached.is_set)
    if how == "tool":
        server.reply(*anthropic_tools(("stop", {}), first_id=7))
        server.reply(*anthropic_reply("Done"))
        await session.prompt("Go")
        assert audit(session) == []
    elif how == "application":
        await child.abort()
    elif how == "parent":
        await session.close()
    await asyncio.wait([work])
    (entry,) = audit(child)
    itself = {"extension": f"{extension.__module__}.{extension.__qualname__}"}
    assert entry == {
        "kind": "run_aborted",
        **{
            "tool": {"by": "parent"},
            "parent": {"by": "parent"},
            "application": {},
            "itself": {**itself, "event": "turn_start"},
        }[how],
    }
    await session.close()


async def test_the_parents_tool_call_does_not_leak_into_the_child(
    server: FakeServer, tool: Delegate
) -> None:
    """Whatever acts in the child fails or changes something, in tasks as well."""

    def busy(pi: ExtensionAPI) -> None:
        def on(data: Any) -> None:
            raise ValueError

        started = asyncio.Event()

        async def later() -> None:
            await started.wait()
            pi.events.emit("later")

        pi.events.on("now", on)
        pi.events.on("later", on)
        tasks = [asyncio.create_task(later())]

        @pi.on("session_start")
        async def start(event: object, ctx: ExtensionContext) -> None:
            pi.events.emit("now")
            started.set()
            tasks.append(asyncio.create_task(later()))
            await asyncio.wait(tasks)

        @pi.on("input")
        def fail(event: object, ctx: ExtensionContext) -> None:
            raise ValueError

        @pi.on("agent_end")
        def end(event: object, ctx: ExtensionContext) -> None:
            pi.events.emit("now")

    server.reply(*anthropic_tools(("delegate", {}), first_id=7))
    server.reply("Overloaded", status=503)
    server.reply(*anthropic_reply("Looked"))
    server.reply(*anthropic_reply("Done"))
    async with await create_agent_session(
        extensions=[busy, tool], on_extension_error=lambda _: None
    ) as session:
        await session.prompt("Go")
        assert tool.child.session_file
        text = tool.child.session_file.read_text("utf-8")
        found = audit(tool.child)
    # The run itself belongs to no extension.
    assert [entry for entry in found if "extension" not in entry] == [
        {
            "kind": "request_retried",
            "request": "answer",
            "cause": "failed",
            "attempt": 1,
        }
    ]
    # Of loading, `session_start` and its task, `input`, and `agent_end` twice.
    assert [entry["kind"] for entry in found].count("handler_failed") == 6
    assert "toolu_7" not in text
    assert "delegate" not in str(found)


async def test_what_the_child_shows_does_not_leak_into_the_parent(
    server: FakeServer, tool: Delegate
) -> None:
    apis: list[ExtensionAPI] = []

    class Teller(UserInterface):
        def notify(self, message: str, type: object = "info") -> None:
            apis[0].events.emit("told", message)

    def tell(pi: ExtensionAPI) -> None:
        apis.append(pi)

        @pi.on("tool_call")
        def check(event: ToolCallEvent, ctx: ExtensionContext) -> None:
            ctx.ui.notify("Checking")

    def fail(data: object) -> None:
        raise ValueError

    server.reply(*anthropic_tools(("bash", {"command": "true"})))
    server.reply(*anthropic_reply("Looked"))
    server.reply(*anthropic_reply("Done"))
    async with await create_agent_session(
        extensions=[tell], on_extension_error=lambda _: None
    ) as session:
        apis[0].events.on("told", fail)
        async with await session.create_child_session(ui=Teller()) as child:
            await child.prompt("Look")
        await session.prompt("Go")
        found = audit(session)
    name = f"{tell.__module__}.{tell.__qualname__}"
    assert found == [
        {
            "kind": "handler_failed",
            "extension": name,
            "channel": "told",
            "error": "ValueError",
        }
    ]


@pytest.mark.usefixtures("sample")
async def test_loaded_extensions_of_both(server: FakeServer) -> None:
    gate = Path("gate.py").absolute()  # noqa: ASYNC240
    gate.write_text("def extension(pi): pass", encoding="utf-8")
    for _ in range(2):
        server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session(
        extensions=["builtin:sample", "gate.py"]
    ) as session:
        await session.prompt("Hi")
        loaded_code = gate.read_bytes()
        gate.write_text("def extension(pi): 'edited'", encoding="utf-8")
        async with await session.create_child_session(session_dir="children") as child:
            await child.prompt("Hi")

    def loaded(source: AgentSession) -> list[dict[str, Any]]:
        assert source.session_file
        (entry,) = (
            e["data"]
            for e in read_all(source.session_file)
            if e.get("customType") == "ppi.audit"
        )
        assert (entry["kind"], entry["reason"]) == ("extensions_loaded", "startup")
        return entry["extensions"]

    builtin = SAMPLES / "sample.py"
    parent = loaded(session)
    assert [extension["name"] for extension in parent] == ["gate.py", "builtin:sample"]
    assert parent[1] == {
        "name": "builtin:sample",
        "source": str(builtin),
        "version": version("ppi-agent"),
        "sha256": hashlib.sha256(builtin.read_bytes()).hexdigest(),
    }
    # The code that the child really runs, and not the edited file.
    assert loaded(child) == [
        {
            "name": "gate.py",
            "source": str(gate),
            "version": None,
            "sha256": hashlib.sha256(loaded_code).hexdigest(),
        }
    ]


async def test_who_changed_the_model_and_compacted_the_child(
    server: FakeServer, tmp_path: Path
) -> None:
    children: list[AgentSession] = []
    barrier = Barrier()

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def arrange() -> None:
            """Arrange the child."""
            children[0].set_model("anthropic/claude-haiku-5-5")
            await children[0].compact("Names")

        @pi.register_command("shrink")
        def shrink(args: str, ctx: ExtensionContext) -> None:
            ctx.compact()

    async with await create_agent_session(extensions=[extension]) as session:
        async with await session.create_child_session(session_dir="children") as child:
            children.append(child)
            for text in ("One", "Two"):
                server.reply(*anthropic_reply(text))
                await child.prompt(text + "x" * 80_000)
            server.reply(*anthropic_tools(("arrange", {})))
            server.reply(*anthropic_reply("Summary"))
            server.reply(*anthropic_reply("Done"))
            await session.prompt("Go")
            assert audit(session) == []
            assert audit(child) == [
                {"kind": "model_changed", "by": "parent"},
                {
                    "kind": "compaction_requested",
                    "by": "parent",
                    "instructions": "Names",
                },
            ]
            # Its own extension stops the run, and not the parent.
            server.reply(*anthropic_reply("Half", barrier))
            work = asyncio.create_task(child.prompt("Go on"))
            await until(barrier.reached.is_set)
            await child.prompt("/shrink")
            await work
            await child.wait_for_idle()
            itself = {"extension": f"{extension.__module__}.{extension.__qualname__}"}
            (stopped,) = [e for e in audit(child) if e["kind"] == "run_aborted"]
            assert stopped == {"kind": "run_aborted", **itself, "command": "shrink"}
