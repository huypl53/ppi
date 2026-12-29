"""`AgentSession.get_branch()`: what the owner of a session reads of its entries (#88)."""

import asyncio
import json
from typing import Any

from fake_server import Barrier, FakeServer, anthropic_reply, anthropic_tools
from test_audit import opened
from test_sessions import read_all

from ppi import AgentSession, ExtensionAPI, ExtensionContext, ToolContext

ON = {"auditChanges": True}
NOTE = {"type": "text", "text": "[note]"}
ADDED = [{"path": ["messages", 0, "content", 1], "after": NOTE}]


def note(pi: ExtensionAPI) -> None:
    """Adds a note to the last message, so that there is a `context_changed` entry."""

    @pi.on("context")
    def add(event: Any, ctx: ExtensionContext) -> Any:
        event["messages"][-1]["content"].append(NOTE)
        return {"messages": event["messages"]}


def audit(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e["data"] for e in entries if e.get("customType") == "ppi.audit"]


def changes(entries: list[dict[str, Any]], kind: str) -> list[Any]:
    return [data["change"] for data in audit(entries) if data["kind"] == kind]


def no_change(entries: list[dict[str, Any]]) -> bool:
    return all("change" not in data for data in audit(entries))


def kinds(entries: list[dict[str, Any]]) -> list[str]:
    return [data["kind"] for data in audit(entries)]


def json_text(entries: list[dict[str, Any]]) -> str:
    return json.dumps(entries)


async def test_without_a_file_the_owner_reads_the_change(server: FakeServer) -> None:
    server.reply(*anthropic_reply("One"))
    seen: list[list[dict[str, Any]]] = []

    def spy(pi: ExtensionAPI) -> None:
        note(pi)

        @pi.on("agent_settled")
        def settled(event: Any, ctx: ExtensionContext) -> None:
            seen.append(ctx.session.get_branch())

    async with await opened(spy, persist=False, settings=ON) as session:
        await session.prompt("Go")
        assert session.session_file is None
        branch = session.get_branch()
        assert changes(branch, "context_changed") == [ADDED]
        # 4: the extension does not get it, in the same run, and sees all the rest.
        assert len(seen) == 1 and no_change(seen[0])
        assert kinds(seen[0]) == kinds(branch)
        # The same entry, as the extension and as the owner read it.
        mine = next(
            e for e in branch if e.get("data", {}).get("kind") == "context_changed"
        )
        theirs = next(
            e for e in seen[0] if e.get("data", {}).get("kind") == "context_changed"
        )
        assert theirs["id"] == mine["id"]
        assert mine["data"] == {**theirs["data"], "change": ADDED}
    # 7: after close.
    assert changes(session.get_branch(), "context_changed") == [ADDED]


async def test_the_entries_equal_those_of_the_file(server: FakeServer) -> None:
    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))

    async with await opened(note, settings=ON) as session:
        await session.prompt("Go")
        file = session.session_file
        assert file
        saved = read_all(file)[1:]
        assert session.get_branch() == saved
        assert changes(saved, "context_changed") == [ADDED]
    assert session.get_branch() == read_all(file)[1:]
    async with await opened(note, session_file=file, settings=ON) as again:
        # As in the file, and what is not saved yet: the entry of this opening waits
        # for the next one that is saved, so that looking at an old session changes it.
        waiting = dict(again.get_branch()[-1])
        assert waiting["data"]["kind"] == "extensions_loaded"
        assert again.get_branch()[:-1] == read_all(file)[1:]
        await again.prompt("More")
        saved = read_all(file)[1:]
    assert again.get_branch() == saved
    assert len(changes(saved, "context_changed")) == 2
    # The second change says that it is the same as the first, which it refers to.
    second = changes(saved, "context_changed")[1][0]
    first = [e for e in saved if e.get("data", {}).get("kind") == "context_changed"][0]
    assert second["path"] == ["messages", 2, "content", 1]
    assert second["sameAs"] == {"entryId": first["id"], "part": 0}


async def test_without_audit_changes_no_entry_has_a_change(server: FakeServer) -> None:
    server.reply(*anthropic_reply("One"))

    async with await opened(note, persist=False) as session:
        await session.prompt("Go")
        branch = session.get_branch()
    assert kinds(branch) == ["extensions_loaded", "context_changed"]
    assert no_change(branch)
    assert json_text(branch).count('"change"') == 0


class Delegator:
    """An extension whose tool starts a child session, and what each instance saw."""

    def __init__(self) -> None:
        self.children: list[AgentSession] = []
        self.seen: list[list[dict[str, Any]]] = []

    def __call__(self, pi: ExtensionAPI) -> None:
        note(pi)

        @pi.register_tool
        async def delegate(ctx: ToolContext) -> str:
            """Delegate."""
            child = await pi.create_child_session()
            self.children.append(child)
            await child.prompt("Look")
            return child.last_assistant_text or ""

        @pi.on("agent_settled")
        def settled(event: Any, ctx: ExtensionContext) -> None:
            self.seen.append(ctx.session.get_branch())


async def test_a_child_session_of_the_program_has_the_change(
    server: FakeServer,
) -> None:
    server.reply(*anthropic_reply("One"))
    seen: list[list[dict[str, Any]]] = []

    def spy(pi: ExtensionAPI) -> None:
        note(pi)

        @pi.on("agent_settled")
        def settled(event: Any, ctx: ExtensionContext) -> None:
            seen.append(ctx.session.get_branch())

    async with await opened(spy, persist=False, settings=ON) as session:
        child = await session.create_child_session()
        await child.prompt("Look")
        assert child.session_file is None
        assert changes(child.get_branch(), "context_changed") == [ADDED]
        # The instance of the extension in the child session does not get it.
        assert len(seen) == 1 and no_change(seen[0])
    assert changes(child.get_branch(), "context_changed") == [ADDED]
    await child.close()
    assert changes(child.get_branch(), "context_changed") == [ADDED]


async def test_a_child_session_of_an_extension_does_not_have_the_change(
    server: FakeServer,
) -> None:
    server.reply(*anthropic_tools(("delegate", {})))
    server.reply(*anthropic_reply("Child answer"))
    delegate = Delegator()

    async with await opened(delegate, persist=False, settings=ON) as session:
        await session.prompt("Go")
        parent = session.get_branch()
    assert [m["role"] for m in session.messages][-2:] == ["toolResult", "assistant"]
    assert len(delegate.children) == 1
    child = delegate.children[0]
    assert child.is_closed
    # One change for each request of the parent. The later ones say that they are the
    # same as the first. The child's entries are not in the branch of the parent.
    found = changes(parent, "context_changed")
    assert found[0] == ADDED and len(found) > 1
    assert all(
        part.keys() == {"path", "sameAs"} for change in found[1:] for part in change
    )
    # The extension that made it, and its instance there, read no change.
    assert kinds(child.get_branch()) == ["extensions_loaded", "context_changed"]
    assert no_change(child.get_branch())
    assert len(delegate.seen) == 2 and all(map(no_change, delegate.seen))


async def test_what_the_caller_changes_changes_nothing(server: FakeServer) -> None:
    server.reply(*anthropic_reply("One"))

    async with await opened(note, persist=False, settings=ON) as session:
        await session.prompt("Go")
        first = session.get_branch()
        last = next(
            e for e in first if e.get("data", {}).get("kind") == "context_changed"
        )
        before = json_text(first)
        first.clear()
        first.append({"type": "lie"})
        last["type"] = "lie"
        last["data"]["kind"] = "lie"
        last["data"]["change"][0]["after"]["text"] = "lie"
        again = session.get_branch()
        assert json_text(again) == before
        assert again[-1] is not last
        assert changes(again, "context_changed") == [ADDED]
        assert kinds(again) == ["extensions_loaded", "context_changed"]
        # The model did not get the note: the change is not the conversation.
        assert [m for m in session.messages if m["role"] == "user"][-1]["content"] == [
            {"type": "text", "text": "Go"}
        ]
        assert session.last_assistant_text == "One"


async def test_it_works_while_a_prompt_runs(server: FakeServer) -> None:
    gate = Barrier()
    server.reply(*anthropic_reply("One"), gate)
    seen: list[list[dict[str, Any]]] = []
    roles: list[list[str]] = []

    async def look(session: AgentSession, seen: list[Any]) -> None:
        await asyncio.to_thread(gate.reached.wait, 5)
        seen.append(session.get_branch())
        roles.append([m["role"] for m in session.messages])

    async with await opened(note, persist=False, settings=ON) as session:
        work = asyncio.create_task(session.prompt("Go"))
        await asyncio.create_task(look(session, seen))
        gate.release()
        await work
    assert seen
    # During the run, with the answer still streaming: the user's message is there,
    # the answer is not, and the change of the context can already be read.
    types = [e["type"] for e in seen[0]]
    assert types[-3:] == ["message", "message", "custom"]
    assert roles == [["system", "user"]]
    assert changes(seen[0], "context_changed") == [ADDED]
    # It is a copy: the entry grew no answer since.
    assert json_text(seen[0]) == json_text(session.get_branch()[: len(seen[0])])
    assert changes(session.get_branch(), "context_changed") == [ADDED]
