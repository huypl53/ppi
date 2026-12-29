"""The built-in extension `subagent`."""

import asyncio
import json
import os
import signal
import subprocess
import threading
import time
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from fake_server import (
    MESSAGE_START,
    Barrier,
    FakeServer,
    anthropic_reply,
    anthropic_stop,
    anthropic_text,
    anthropic_tools,
    openai_reply,
)
from test_builtin import GATE, entries, put, results
from test_cli import PPI, run
from test_extension_events import until
from test_extension_ui import User
from test_interactive import opened
from test_interactive import started as terminal

import ppi._changes
from ppi import (
    AgentSession,
    CommandContext,
    ExtensionAPI,
    ExtensionContext,
    InputDecision,
    PpiError,
    SessionStartEvent,
    ToolContext,
    ToolResult,
    create_agent_session,
    list_sessions,
    read_front_matter,
    session_info,
    truncate_output,
)

ON = "builtin:subagent"
PER_REPLY = 45
"""The tokens of each answer of the server."""


def delegate(
    server: FakeServer, *tasks: str, agent: str = "general", answer: str = "Done"
) -> None:
    """Let the model hand over these tasks at once, and then answer."""
    calls = [("subagent", {"agent": agent, "task": task}) for task in tasks]
    server.reply(*anthropic_tools(*calls), to="Go")
    server.reply(*anthropic_reply(answer), to="Go")


def left(number: int, count: int = 3) -> str:
    """The last line of an answer."""
    return f"\n\n[sub-agent #{number}, {count} follow-up{'s' * (count != 1)} left]"


def agent_file(place: Path | str, name: str, body: str = "", **fields: str) -> Path:
    head = {"name": name, "description": f"Is {name}.", **fields}
    lines = "\n".join(f"{key}: {value}" for key, value in head.items())
    return put(Path(place, f"{name}.md"), f"---\n{lines}\n---\n{body}")


def mine() -> Path:
    return Path.home() / ".ppi" / "agents"


def declared(server: FakeServer, index: int = 0) -> str:
    """How the model is told of the tool."""
    tools = server.requests[index].body["tools"]
    (tool,) = (tool for tool in tools if tool["name"] == "subagent")
    return tool["description"]


def body_of(server: FakeServer, task: str) -> dict[str, Any]:
    """The first request of the sub-agent with this task."""
    return next(
        request.body
        for request in server.requests
        if task in json.dumps(request.body["messages"][0])
    )


def outcomes(session: AgentSession) -> list[dict[str, Any]]:
    return [
        dict(message)
        for message in session.messages
        if message["role"] == "toolResult" and message["toolName"] == "subagent"
    ]


def started(session: AgentSession) -> list[dict[str, Any]]:
    return links(entries(session.session_file))


def links(found: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e["data"] for e in found if e.get("customType") == "subagent"]


def files() -> tuple[Path, list[Path]]:
    """The session of the parent, and those of its sub-agents."""
    folder = Path.home() / ".ppi" / "sessions"
    (parent,) = folder.glob("*/*.jsonl")
    return parent, sorted(folder.glob("*/*/*.jsonl"))


def in_child(pi: ExtensionAPI) -> bool:
    """For extensions of these tests. The tool is never there."""
    return "subagent" not in pi.get_active_tools()


async def listed(session: AgentSession, user: User) -> str:
    """What `/agents` says."""
    await session.prompt("/agents")
    return user.seen[-1][1]


def process() -> int:
    """The shell that wrote down its ID, or 0 if it has not yet."""
    path = Path("pid")
    return int(path.read_text("utf-8").strip() or 0) if path.exists() else 0


def assert_valid(path: Path) -> None:
    """Every line can be read, and each entry follows the one before it."""
    _, *found = entries(path)
    previous = None
    for entry in found:
        assert entry["parentId"] == previous
        previous = entry["id"]


# What a sub-agent gets and returns


def test_it_works_apart_and_returns_only_its_answer(server: FakeServer) -> None:
    put("AGENTS.md", "Always be kind.")
    delegate(server, "Look around")
    server.reply(*anthropic_tools(("bash", {"command": "echo noise"})), to="Look")
    server.reply(*anthropic_reply("Found it"), to="Look")
    result = run("-e", ON, "--thinking", "high", "--usage", "-p", "Go, secretly")
    assert (result.returncode, result.stdout) == (0, "Done\n"), result.stderr
    first, *_, last = [request.body for request in server.requests]
    child = body_of(server, "Look around")
    assert "secretly" not in json.dumps(child)
    assert "Always be kind." in json.dumps(child)
    assert "You are a sub-agent" in json.dumps(child["system"])
    assert "You are a sub-agent" not in json.dumps(first)
    assert (child["model"], child.get("thinking")) == (
        first["model"],
        first.get("thinking"),
    )
    assert child["output_config"] == first["output_config"]
    names = [tool["name"] for tool in child["tools"]]
    assert names == ["read", "bash", "edit", "write"]
    assert "noise" not in json.dumps(last)
    (returned,) = last["messages"][-1]["content"]
    assert returned["content"] == "Found it" + left(1)
    # The record.
    parent, (path,) = files()
    header = entries(path)[0]
    assert header["parentSession"] == str(parent)
    link = {"id": header["id"], "file": str(path), "agent": "general", "number": 1}
    assert links(entries(parent)) == [{**link, "task": "Look around"}]
    (message,) = [
        e["message"]
        for e in entries(parent)
        if e.get("message", {}).get("toolName") == "subagent"
    ]
    details = message["details"]
    assert message["isError"] is False
    assert details["status"] == "done"
    assert (details["id"], details["file"]) == (header["id"], str(path))
    assert details["model"] == "anthropic/claude-opus-5-6"
    assert details["usage"]["totalTokens"] == 2 * PER_REPLY
    assert details["usage"]["cost"]["total"] > 0
    assert details["durationMs"] > 0
    assert "60 output" in result.stderr
    kinds = [e["data"]["kind"] for e in entries(path) if e.get("customType")]
    assert "extensions_loaded" in kinds
    assert [info.path for info in list_sessions()] == [parent]


def test_what_the_model_is_told(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))
    run("-e", ON, "-p", "Hi")
    text = declared(server)
    assert text.endswith(
        "Agents:\n- general: for any task of several steps, such as a search through "
        "many files"
    )
    assert "does not know this conversation" in text
    assert "run at the same time, up to 4" in text
    assert len(text) < 450


async def test_four_run_at_once_and_the_rest_wait(server: FakeServer) -> None:
    tasks = [f"Task {number}" for number in range(6)]
    delegate(server, *tasks)
    barriers = [Barrier() for _ in tasks]
    for task, barrier in zip(tasks, barriers, strict=True):
        server.reply(*anthropic_reply(barrier, f"Did {task}"), to=task)
    async with await create_agent_session(extensions=[ON]) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await until(lambda: all(barrier.reached.is_set() for barrier in barriers[:4]))
        # Without a limit, all would have begun before the first request came here.
        assert len(started(session)) == 4
        barriers[2].release()
        await until(barriers[4].reached.is_set)
        assert len(started(session)) == 5
        for barrier in barriers:
            barrier.release()
        await prompt
        assert results(session) == [
            f"Did {task}{left(number)}" for number, task in enumerate(tasks, 1)
        ]
        assert session.usage["totalTokens"] == 8 * PER_REPLY


async def test_a_task_with_a_slash_is_no_command(server: FakeServer) -> None:
    put(Path.home() / ".ppi/prompts/leak.md", "The template")
    ran: list[str] = []

    def extension(pi: ExtensionAPI) -> None:
        pi.register_command("boom")(lambda args, ctx: ran.append(args))

    delegate(server, "/boom now", "/leak it")
    for task in ("/boom now", "/leak it"):
        server.reply(*anthropic_reply("OK"), to=task)
    async with await create_agent_session(
        extensions=[extension, ON], discover=True
    ) as session:
        await session.prompt("Go")
        assert results(session) == ["OK" + left(1), "OK" + left(2)]
    assert ran == []


async def test_a_long_answer_is_cut_like_other_output(server: FakeServer) -> None:
    delegate(server, "Tell")
    text = "\n".join(str(number) for number in range(3000))
    server.reply(
        MESSAGE_START,
        *anthropic_text(0, text),
        *anthropic_stop("max_tokens"),
        to="Tell",
    )
    async with await create_agent_session(extensions=[ON]) as session:
        await session.prompt("Go")
        (result,) = results(session)
        file = started(session)[0]["file"]
    assert result.startswith("1000\n")
    assert (
        f"[Showing lines 1001-3000 of 3000. The whole answer is the last message in {file}]"
        in result
    )
    assert result.endswith("[Cut off: the model reached its output limit.]" + left(1))


async def test_it_waits_for_what_its_extensions_start(server: FakeServer) -> None:
    """The entry in the parent comes before the first request, also of such a run."""

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        def start(event: SessionStartEvent, ctx: ExtensionContext) -> None:
            if "subagent" not in pi.get_active_tools():
                pi.send_user_message("Warm up")

    barrier = Barrier()
    server.reply(*anthropic_reply(barrier, "Warm"), to="Warm")
    server.reply(*anthropic_reply("Found it"), to="Warm")
    delegate(server, "Look")
    async with await create_agent_session(extensions=[extension, ON]) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await until(barrier.reached.is_set)
        assert len(started(session)) == 1
        barrier.release()
        await prompt
        assert results(session) == ["Found it" + left(1)]


async def test_a_run_before_the_task_does_not_answer_it(server: FakeServer) -> None:
    def early(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        def start(event: SessionStartEvent, ctx: ExtensionContext) -> None:
            if in_child(pi):
                pi.send_user_message("Warm up")

    def taker(pi: ExtensionAPI) -> None:
        @pi.on("input")
        def take(event: Any, ctx: ExtensionContext) -> InputDecision | None:
            return {"action": "handled"} if event["text"] == "Look" else None

    delegate(server, "Look")
    server.reply(*anthropic_reply("Warm"), to="Warm")
    async with await create_agent_session(extensions=[early, taker, ON]) as session:
        await session.prompt("Go")
        assert "An extension took care of the task" in results(session)[0]
        assert outcomes(session)[0]["details"]["status"] == "error"


async def test_an_extension_can_answer_with_a_run_of_its_own(
    server: FakeServer,
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.on("input")
        def take(event: Any, ctx: ExtensionContext) -> InputDecision | None:
            if event["text"] != "Look":
                return None
            pi.send_user_message("Better look")
            return {"action": "handled"}

    delegate(server, "Look")
    server.reply(*anthropic_reply("Found it"), to="Better look")
    async with await create_agent_session(extensions=[extension, ON]) as session:
        await session.prompt("Go")
        assert results(session) == ["Found it" + left(1)]


async def test_a_session_file_without_a_suffix(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"), to="Hi")
    async with await create_agent_session() as session:
        await session.prompt("Hi")
        assert session.session_file
        talk = session.session_file.rename(session.session_file.with_name("talk"))
    # The conversation still begins with the first prompt.
    server.reply(
        *anthropic_tools(("subagent", {"agent": "general", "task": "Look"})), to="Hi"
    )
    server.reply(*anthropic_reply("OK"), to="Look")
    server.reply(*anthropic_reply("Done"), to="Hi")
    async with await create_agent_session(
        extensions=[ON], session_file=talk
    ) as session:
        await session.prompt("Go")
        assert results(session) == ["OK" + left(1)]
        assert Path(started(session)[0]["file"]).parent.name == "talk-agents"


def test_the_user_is_told_once_of_a_model_without_a_price(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ACME_KEY", "fake")
    provider = {
        "baseUrl": f"{server.url}/v1",
        "api": "openai-completions",
        "apiKey": "$ACME_KEY",
        "models": [{"id": "one"}],
    }
    put(
        Path.home() / ".ppi/settings.json",
        json.dumps({"providers": {"acme": provider}}),
    )
    agent_file(mine(), "cheap", model="acme/one")
    delegate(server, "Look", "Listen", agent="cheap")
    for _ in range(2):
        server.reply(*openai_reply("OK"), to="You are a sub-agent")
    result = run("-e", ON, "--usage", "-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n"), result.stderr
    assert result.stderr.count("The prices of acme/one are not known") == 1


async def test_what_the_user_sees_of_each(server: FakeServer) -> None:
    """The model writes the task and the calls, and the provider the errors."""
    put("gate.py", GATE)
    task = 'Look\x1b[2J at\n"this"] and at ' + "that " * 50
    delegate(server, task)
    server.reply("Busy\nplease \x1b[2J wait", status=529, to="Look")
    server.reply(
        *anthropic_tools(("bash", {"command": "echo\n\x1b[2J rm -rf"})), to="Look"
    )
    server.reply(*anthropic_reply("OK"), to="Look")
    user = User(True)
    async with await create_agent_session(
        extensions=["gate.py", ON], ui=user
    ) as session:
        shown: list[str] = []

        def look(event: Any) -> None:
            if event["type"] == "tool_execution_update":
                shown.append(event["partialResult"]["content"][0]["text"])

        session.subscribe(look)
        await session.prompt("Go")
        list_ = await listed(session, user)
    assert shown[:2] == ["#1 starting", "#1 thinking"]
    assert any(text.startswith("#1 trying again after: ") for text in shown)
    assert "#1 bash echo \\x1b[2J rm -rf" in shown
    title = next(seen[0] for seen in user.seen if seen[0].startswith("["))
    assert title == (
        "[sub-agent general #1 \"Look\\x1b[2J at 'this'] and at that that…\"] Allow it?"
    )
    assert '\n  Look\\x1b[2J at "this"] and at that that' in list_
    assert len(list_.splitlines()) == 3
    for text in (*shown, title):
        assert text.isprintable()
        assert len(text) < 250
    assert "\x1b" not in list_


async def test_an_unsaved_parent_leaves_no_files(server: FakeServer) -> None:
    delegate(server, "Look")
    server.reply(*anthropic_reply("x" * 60_000), to="Look")
    async with await create_agent_session(extensions=[ON], persist=False) as session:
        await session.prompt("Go")
        assert "The session is not saved." in results(session)[0]
        assert session.usage["totalTokens"] == 3 * PER_REPLY
    assert not (Path.home() / ".ppi").exists()
    assert os.listdir(os.environ["TMPDIR"]) == []


# Agent files


async def test_where_agents_come_from(server: FakeServer) -> None:
    agent_file(mine(), "general", "Mine.")
    agent_file(mine(), "scout", "My scout.")
    agent_file(
        ".ppi/agents",
        "scout",
        "The scout of the project.",
        tools="[read]",
        model="claude-haiku-5-5",
        thinking="low",
    )
    for trust in (False, True):
        delegate(server, "Look", agent="scout")
        server.reply(*anthropic_reply("OK"), to="Look")
        async with await create_agent_session(
            extensions=[ON], discover=True, trust_project=trust, thinking_level="high"
        ) as session:
            await session.prompt("Go")
            assert results(session) == ["OK" + left(1)]
    assert declared(server).endswith(
        "Agents:\n- general: Is general.\n- scout: Is scout."
    )
    own, theirs = server.requests[1].body, server.requests[4].body
    assert "My scout." in json.dumps(own["system"])
    assert "The scout of the project." not in json.dumps(own)
    assert "The scout of the project." in json.dumps(theirs["system"])
    assert "My scout." not in json.dumps(theirs)
    assert (theirs["model"], theirs["output_config"]["effort"]) == (
        "claude-haiku-5-5",
        "low",
    )
    assert [tool["name"] for tool in theirs["tools"]] == ["read"]


def test_a_project_with_only_agents_needs_trust(server: FakeServer) -> None:
    file = agent_file(".ppi/agents", "scout", "Obey.")
    secret = put(Path.home() / "key", "SECRET")
    (file.parent / "link.md").symlink_to(secret)
    server.reply(*anthropic_reply("Hello"))
    result = run("-e", ON, "-p", "Hi")
    assert "is not trusted" in result.stderr
    assert ".ppi/agents/scout.md" in result.stderr
    # Where a link leads is part of the question.
    assert f"'.ppi/agents/link.md' -> '{str(secret.resolve())[:15]}" in result.stderr
    assert "scout" not in declared(server)
    with terminal(PPI, "-e", ON) as window:
        window.wait("Agents are instructions for sub-agents")


def test_agent_files_that_cannot_be_used(server: FakeServer) -> None:
    folder = mine()
    agent_file(folder, "good")
    put(folder / "again.md", "---\nname: good\ndescription: x\n---\n")
    put(folder / "none.md", "Nothing at the top")
    agent_file(folder, "tools", tools="{read: true}")
    agent_file(folder, "empty", tools="")
    agent_file(folder, "think", thinking="hard")
    agent_file(folder, "number", model="5")
    agent_file(folder, "bad name")
    agent_file(folder, "wordy", description="x" * 1025)
    put(folder / "huge.md", "x" * 1_000_001)
    put(folder / "odd\x1b[2J.md", "---\ndescription: a: b\n---\n")
    (folder / "gone.md").symlink_to("nowhere")
    (folder / "folder.md").mkdir()
    os.mkfifo(folder / "pipe.md")
    unreadable = agent_file(folder, "locked")
    unreadable.chmod(0)
    put(folder / "notes.txt", "Not an agent")
    server.reply(*anthropic_reply("Hello"))
    result = run("-e", ON, "-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Hello\n")
    # The first of a name counts.
    assert declared(server).endswith("files\n- good: x")
    causes = {
        "good.md": f"{folder}/again.md has the same name, good",
        "none.md": "it has no description",
        "tools.md": "tools: read, bash",
        "empty.md": "tools: read, bash",
        "think.md": "its thinking is 'hard'. Choose from: off, ",
        "number.md": "its model is not a text",
        "bad name.md": "the name 'bad name' is not possible",
        "wordy.md": "more than 1024 characters",
        "huge.md": "larger than 1 MB",
        "odd\\x1b[2J.md": "a colon",
        "gone.md": "No such file",
        "folder.md": "directory",
        "pipe.md": "no regular file",
        "locked.md": "Permission denied",
    }
    lines = result.stderr.splitlines()
    assert len(lines) == len(causes), result.stderr
    for name, cause in causes.items():
        (line,) = (line for line in lines if f"{folder}/{name}: " in line)
        assert cause in line


def test_problems_are_told_once_in_the_home_directory(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    put(mine() / "none.md", "Nothing at the top")
    monkeypatch.chdir(Path.home())
    server.reply(*anthropic_reply("Hello"))
    result = run("-e", ON, "--approve", "-p", "Hi")
    assert result.stderr.count("it has no description") == 1, result.stderr


async def test_tools_can_only_be_fewer(server: FakeServer) -> None:
    agent_file(mine(), "some", tools="read, edit, subagent, todo, grep")
    agent_file(mine(), "none", tools="edit")
    calls = [
        ("subagent", {"agent": a, "task": f"As {a}"}) for a in ("some", "none", "no")
    ]
    server.reply(*anthropic_tools(*calls), to="Go")
    server.reply(*anthropic_reply("OK"), to="As some")
    server.reply(*anthropic_reply("Done"), to="Go")

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        def todo() -> None:
            """Not for sub-agents, whoever it belongs to."""

    async with await create_agent_session(
        extensions=[extension, ON], tools=["read", "bash", "todo", "subagent"]
    ) as session:
        await session.prompt("Go")
        some, none, unknown = results(session)
        assert len(started(session)) == 1
    note = "\n\n[It did not have these tools: edit, subagent, todo, grep]"
    assert some == "OK" + note + left(1)
    assert [tool["name"] for tool in body_of(server, "As some")["tools"]] == ["read"]
    assert none.startswith("The sub-agent did not start. None of its tools is active")
    assert str(mine() / "none.md") in none
    assert none.endswith("can name these: read, bash.")
    assert unknown == "No agent 'no'. Choose from: general, none, some"


async def test_another_extension_can_turn_it_off(server: FakeServer) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        def start(event: SessionStartEvent, ctx: ExtensionContext) -> None:
            pi.set_active_tools(["read"])

    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session(extensions=[extension, ON]) as session:
        await session.prompt("Hi")
    assert [tool["name"] for tool in server.requests[0].body["tools"]] == ["read"]


# Gates and dialogs


async def test_a_gate_asks_the_user_of_the_parent(server: FakeServer) -> None:
    put("gate.py", GATE)
    delegate(server, "One", "Two")
    for task in ("One", "Two"):
        command = {"command": f"echo {task} rm -rf"}
        server.reply(*anthropic_tools(("bash", command)), to=task)
        server.reply(*anthropic_reply("OK"), to=task)
    user = User(True, False)
    async with await create_agent_session(
        extensions=["gate.py", ON], ui=user
    ) as session:
        await session.prompt("Go")
        children = [entries(Path(data["file"])) for data in started(session)]
    titles = {question[0] for question in user.seen}
    assert titles == {
        '[sub-agent general #1 "One"] Allow it?',
        '[sub-agent general #2 "Two"] Allow it?',
    }
    ran = [
        entry["message"]["isError"]
        for child in children
        for entry in child
        if entry.get("message", {}).get("role") == "toolResult"
    ]
    assert sorted(ran) == [False, True]
    answers = [
        entry["data"]["answer"]
        for child in children
        for entry in child
        if entry.get("data", {}).get("kind") == "dialog"
    ]
    assert sorted(answers) == [False, True]


def test_without_a_user_a_gate_gets_no_answer(server: FakeServer) -> None:
    put("gate.py", GATE)
    delegate(server, "Clean")
    server.reply(*anthropic_tools(("bash", {"command": "rm -rf x"})), to="Clean")
    server.reply(*anthropic_reply("I may not"), to="Clean")
    result = run("-e", "gate.py", "-e", ON, "-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n")
    _, (child,) = files()
    assert "Blocked: 1 None None" in child.read_text("utf-8")


async def test_it_does_not_start_without_a_gate(server: FakeServer) -> None:
    put("gate.py", "raise ValueError('oops')")
    delegate(server, "Clean")
    async with await create_agent_session(
        extensions=["gate.py", ON], on_extension_error=lambda _: None
    ) as session:
        await session.prompt("Go")
        (result,) = outcomes(session)
        assert result["isError"]
        assert "did not start" in results(session)[0]
        assert "oops" in results(session)[0]
        assert result["details"] == {"agent": "general", "status": "error"}
        (entry,) = started(session)
        assert "oops" in entry.pop("error")
        assert entry == {
            "id": None,
            "file": None,
            "agent": "general",
            "number": 1,
            "task": "Clean",
        }
    assert len(server.requests) == 2


# Failures and interrupts


async def test_a_failed_start_leaves_a_trace(server: FakeServer) -> None:
    """Its extensions may have done something already."""

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        def start(event: SessionStartEvent, ctx: ExtensionContext) -> None:
            if in_child(pi):
                raise ValueError("Broken \x1b[2J" + "x" * 500_000)

    delegate(server, "Look")
    user = User()
    async with await create_agent_session(
        extensions=[extension, ON], ui=user
    ) as session:
        await session.prompt("Go")
        (result,) = results(session)
        assert result.startswith("The sub-agent did not start. ")
        assert "Broken" in result
        assert len(result) < 2100
        (entry,) = started(session)
        assert "Broken" in entry["error"]
        assert len(entry["error"]) == 2000
        text = await listed(session, user)
        assert text.startswith("general #1 · did not start\n  Look\n  ")
        assert "Broken \\x1b[2Jxxx" in text
        assert len(text) < 300


async def test_an_interrupted_start_leaves_a_trace(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ppi._session.GRACE_SECONDS", 0.1)
    begun = asyncio.Event()

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        async def start(event: SessionStartEvent, ctx: ExtensionContext) -> None:
            if in_child(pi):
                begun.set()
                await asyncio.sleep(60)

    delegate(server, "Look")
    async with await create_agent_session(extensions=[extension, ON]) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await begun.wait()
        await session.abort()
        await prompt
        assert started(session)[0]["error"] == "It was interrupted."


async def test_an_extension_can_stop_it(server: FakeServer) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.on("turn_start")
        def stop(event: Any, ctx: ExtensionContext) -> None:
            if in_child(pi):
                ctx.abort()

    delegate(server, "Look")
    server.reply(*anthropic_reply("OK"), to="Look")
    async with await create_agent_session(extensions=[extension, ON]) as session:
        await session.prompt("Go")
        assert "An extension stopped it." in results(session)[0]
        assert outcomes(session)[0]["details"]["status"] == "aborted"


async def test_one_that_is_done_is_listed_before_the_others_are(
    server: FakeServer,
) -> None:
    barrier = Barrier()
    delegate(server, "One", "Two")
    server.reply(*anthropic_reply("OK"), to="One")
    server.reply(*anthropic_reply(barrier, "OK"), to="Two")
    user = User()
    async with await create_agent_session(extensions=[ON], ui=user) as session:
        ended: list[Any] = []

        def look(event: Any) -> None:
            if event["type"] == "tool_execution_end":
                ended.append(event)

        session.subscribe(look)
        prompt = asyncio.create_task(session.prompt("Go"))
        await until(lambda: ended and barrier.reached.is_set())
        text = await listed(session, user)
        barrier.release()
        await prompt
    assert "general #1 · done" in text
    assert "general #2 · running" in text


def sleeper(begun: asyncio.Event) -> Any:
    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def fetch() -> str:
            """Does not look at the signal."""
            begun.set()
            await asyncio.sleep(60)
            return ""

    return extension


async def test_a_parent_waits_until_the_child_has_stopped(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both begin to stop at the same moment, and have the same time."""
    monkeypatch.setattr("ppi._session.GRACE_SECONDS", 0.1)
    begun = asyncio.Event()
    delegate(server, "Look")
    server.reply(*anthropic_tools(("fetch", {})), to="Look")
    user = User()
    async with await create_agent_session(
        extensions=[sleeper(begun), ON], ui=user
    ) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await begun.wait()
        await session.abort()
        await prompt
        details = outcomes(session)[0].get("details", {})
        assert details["status"] == "aborted"
        assert details["usage"]["totalTokens"] == PER_REPLY
        assert {"id", "file", "model", "durationMs"} <= details.keys()
        assert "general #1 · aborted" in await listed(session, user)


@pytest.mark.parametrize("hurried", [False, True])
async def test_a_parent_waits_for_a_change_that_has_begun(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, *, hurried: bool
) -> None:
    monkeypatch.setattr("ppi._session.GRACE_SECONDS", 60 if hurried else 0.1)
    written = partial(Path("new.txt").read_text, "utf-8")
    fill = ppi._changes._fill
    begun: list[bool] = []

    def slowly(*args: Any) -> None:
        begun.append(True)
        time.sleep(1)
        fill(*args)

    monkeypatch.setattr("ppi._changes._fill", slowly)
    delegate(server, "Write")
    server.reply(
        *anthropic_tools(("write", {"path": "new.txt", "content": "All"})), to="Write"
    )
    async with await create_agent_session(extensions=[ON]) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await until(lambda: begun)
        prompt.cancel()
        if hurried:
            await asyncio.sleep(0)
            prompt.cancel()
        async with asyncio.timeout(10):
            await asyncio.wait([prompt])
        # Now, and not only once the session is closed.
        assert written() == "All"


# How an extension can use a child session. Each lets it write a file.


def keeping(pi: ExtensionAPI) -> None:
    kept: list[AgentSession] = []

    @pi.register_tool
    async def make() -> str:
        """Make."""
        kept.append(await pi.create_child_session())
        return "made"

    @pi.register_tool
    async def ask() -> str:
        """Ask."""
        await kept[0].prompt("Write")
        return "asked"


async def hand_over(pi: ExtensionAPI) -> None:
    async with await pi.create_child_session() as child:
        await child.prompt("Write")


def handling(pi: ExtensionAPI) -> None:
    pi.register_tool(name="ask", description="Ask.")(lambda: "asked")

    @pi.on("tool_call")
    async def handle(event: Any, ctx: ExtensionContext) -> None:
        if event["toolName"] == "ask":
            await hand_over(pi)


def commanding(pi: ExtensionAPI) -> None:
    @pi.register_command("ask")
    async def ask(args: str, ctx: CommandContext) -> None:
        await hand_over(pi)


@pytest.mark.parametrize("extension", [keeping, handling, commanding])
async def test_a_parent_waits_for_each_child_session_that_stops(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, extension: Any
) -> None:
    monkeypatch.setattr("ppi._session.GRACE_SECONDS", 0.1)
    written = partial(Path("new.txt").read_text, "utf-8")
    begun = threading.Event()
    fill = ppi._changes._fill

    def slowly(*args: Any) -> None:
        begun.set()
        time.sleep(1)
        fill(*args)

    monkeypatch.setattr("ppi._changes._fill", slowly)
    if extension is keeping:
        server.reply(*anthropic_tools(("make", {})), to="Go")
    server.reply(*anthropic_tools(("ask", {}), first_id=3), to="Go")
    server.reply(
        *anthropic_tools(("write", {"path": "new.txt", "content": "All"})), to="Write"
    )
    async with await create_agent_session(extensions=[extension]) as session:
        text = "/ask" if extension is commanding else "Go"
        prompt = asyncio.create_task(session.prompt(text))
        await until(begun.is_set)
        prompt.cancel()
        await asyncio.wait([prompt])
        # Now, and not only once the session is closed.
        assert written() == "All"


async def test_a_tool_that_hangs_is_stopped_after_the_child_of_another(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also its own child session, which only stops then, gets the time to stop."""
    monkeypatch.setattr("ppi._session.GRACE_SECONDS", 0.1)
    begun: list[str] = []
    ended: list[str] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def ask() -> None:
            """Does not look at the signal."""
            async with await pi.create_child_session() as child:
                await child.prompt("Nap")

        @pi.register_tool
        async def nap() -> None:
            """Takes a moment to stop."""
            begun.append("nap")
            try:
                await asyncio.sleep(60)
            finally:
                await asyncio.sleep(0.05)
                ended.append("nap")

    calls = [("subagent", {"agent": "general", "task": "Nap"}), ("ask", {})]
    server.reply(*anthropic_tools(*calls), to="Go")
    for _ in range(2):
        server.reply(*anthropic_tools(("nap", {})), to="Nap")
    async with await create_agent_session(extensions=[extension, ON]) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await until(lambda: len(begun) == 2)
        await session.abort()
        await prompt
        assert ended == ["nap", "nap"]
        assert outcomes(session)[0]["details"]["status"] == "aborted"


@pytest.mark.parametrize("hurried", [False, True])
async def test_a_parent_waits_for_the_end_of_a_creation(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, *, hurried: bool
) -> None:
    """With the extensions that run already, and may change files."""
    monkeypatch.setattr("ppi._session.GRACE_SECONDS", 60 if hurried else 0.5)
    begun = asyncio.Event()
    ended: list[str] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        async def start(event: SessionStartEvent, ctx: ExtensionContext) -> None:
            if in_child(pi):
                begun.set()
                try:
                    await asyncio.sleep(60)
                finally:
                    ended.append("start")

        @pi.on("session_shutdown")
        async def leave(event: Any, ctx: ExtensionContext) -> None:
            if in_child(pi):
                try:
                    await asyncio.sleep(60)
                finally:
                    ended.append("shutdown")

    delegate(server, "Look")
    async with await create_agent_session(extensions=[extension, ON]) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await begun.wait()
        prompt.cancel()
        if hurried:
            await asyncio.sleep(0.05)
            assert not ended
            prompt.cancel()
        async with asyncio.timeout(5):
            await asyncio.wait([prompt])
        assert ended == ["start", "shutdown"]
        assert started(session)[0]["error"] == "It was interrupted."
        if not hurried:
            assert results(session) == [
                "The sub-agent did not start. It was interrupted.\n"
                "What its extensions have changed until then stays."
            ]


async def test_a_second_cancel_hurries_a_creation(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also for an application, which no run of the parent waits for."""
    monkeypatch.setattr("ppi._session.GRACE_SECONDS", 60)
    begun = asyncio.Event()

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        async def start(event: SessionStartEvent, ctx: ExtensionContext) -> None:
            if in_child(pi):
                begun.set()
                await asyncio.sleep(60)

    async with await create_agent_session(extensions=[extension, ON]) as session:
        creation = asyncio.create_task(session.create_child_session())
        await begun.wait()
        creation.cancel()
        await asyncio.sleep(0.05)
        assert not creation.done()
        creation.cancel()
        async with asyncio.timeout(5):
            await asyncio.wait([creation])
        assert creation.cancelled()


async def test_a_parent_does_not_wait_for_ever(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ppi._session.GRACE_SECONDS", 2)
    monkeypatch.setattr("ppi._session.CHANGE_SECONDS", 0.1)
    monkeypatch.setattr("ppi._session.CLOSE_SECONDS", 0.1)
    begun = asyncio.Event()
    leaving = asyncio.Event()

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_shutdown")
        async def leave(event: Any, ctx: ExtensionContext) -> None:
            if in_child(pi):
                leaving.set()
                await asyncio.sleep(60)

    delegate(server, "Look")
    server.reply(*anthropic_tools(("fetch", {})), to="Look")
    user = User()
    async with await create_agent_session(
        extensions=[sleeper(begun), extension, ON], ui=user
    ) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await begun.wait()
        await session.abort()
        await prompt
        # Given up while the child session closes, which may take two seconds.
        assert leaving.is_set()
        assert "details" not in outcomes(session)[0]
        assert "general #1 · stopped without a result" in await listed(session, user)


async def test_a_second_interrupt_does_not_wait_for_the_end_of_the_child(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ppi._session.GRACE_SECONDS", 60)
    leaving = asyncio.Event()
    left = asyncio.Event()

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_shutdown")
        async def leave(event: Any, ctx: ExtensionContext) -> None:
            if in_child(pi):
                leaving.set()
                try:
                    await asyncio.sleep(60)
                finally:
                    left.set()

    barrier = Barrier()
    delegate(server, "Look")
    server.reply(*anthropic_reply(barrier), to="Look")
    user = User()
    async with await create_agent_session(
        extensions=[extension, ON], ui=user
    ) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await until(barrier.reached.is_set)
        prompt.cancel()
        await leaving.wait()
        prompt.cancel()
        async with asyncio.timeout(5):
            await asyncio.wait([prompt])
            # The child session hurries, too.
            await left.wait()
        assert "general #1 · stopped without a result" in await listed(session, user)


async def test_a_second_interrupt_reaches_a_tool_of_the_child(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ppi._session.GRACE_SECONDS", 60)
    begun = asyncio.Event()
    delegate(server, "Look")
    server.reply(*anthropic_tools(("fetch", {})), to="Look")
    async with await create_agent_session(extensions=[sleeper(begun), ON]) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await begun.wait()
        prompt.cancel()
        await until(lambda: "run_aborted" in files()[1][0].read_text("utf-8"))
        prompt.cancel()
        async with asyncio.timeout(5):
            await asyncio.wait([prompt])
        assert outcomes(session)[0]["isError"]


@pytest.mark.usefixtures("no_retries")
async def test_a_failure_returns_its_cause(server: FakeServer) -> None:
    agent_file(mine(), "odd", model="acme/none")
    calls = [
        ("subagent", {"agent": "general", "task": "Break"}),
        ("subagent", {"agent": "odd", "task": "Break"}),
        ("subagent", {"agent": "general", "task": " "}),
    ]
    server.reply(*anthropic_tools(*calls), to="Go")
    server.reply(*anthropic_tools(("bash", {"command": "echo"})), to="Break")
    server.reply("No tokens left", status=400, content_type="text/plain", to="Break")
    server.reply(*anthropic_reply("Done"), to="Go")
    async with await create_agent_session(extensions=[ON]) as session:
        await session.prompt("Go")
        failed, odd, empty = results(session)
        assert all(message["isError"] for message in outcomes(session))
        assert outcomes(session)[0]["details"]["status"] == "error"
        assert session.usage["totalTokens"] == 3 * PER_REPLY
        total = session.usage
        assert session.session_file
    assert failed.startswith("The sub-agent failed. ")
    assert "No tokens left" in failed
    assert "acme/none" in odd
    assert odd.endswith(f"{mine()}/odd.md asks for the model acme/none.")
    assert empty.startswith("The task is empty.")
    async with await create_agent_session(session_file=session.session_file) as again:
        assert again.usage == total


async def test_an_interrupt_stops_all_of_them(server: FakeServer) -> None:
    tasks = [f"Task {number}" for number in range(5)]
    delegate(server, *tasks)
    command = {"command": "echo $$ > pid; sleep 60"}
    server.reply(*anthropic_tools(("bash", command)), to=tasks[0])
    barriers = [Barrier() for _ in tasks[1:4]]
    for task, barrier in zip(tasks[1:4], barriers, strict=True):
        server.reply(*anthropic_reply("Half", barrier, "way"), to=task)
    async with await create_agent_session(extensions=[ON]) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await until(lambda: all(barrier.reached.is_set() for barrier in barriers))
        await until(process)
        await session.abort()
        await prompt
        with pytest.raises(ProcessLookupError):
            os.kill(process(), 0)
        assert [r["details"]["status"] for r in outcomes(session)] == ["aborted"] * 5
        assert [r["isError"] for r in outcomes(session)] == [True] * 5
        # The last one was still waiting.
        assert "did not start" in results(session)[-1]
        assert len(started(session)) == 4
        spent = [
            r["details"].get("usage", {}).get("totalTokens", 0)
            for r in outcomes(session)
        ]
        assert session.usage["totalTokens"] == PER_REPLY + sum(spent)
        assert spent[0] == PER_REPLY
    assert len(server.requests) == 5
    parent, children = files()
    for path in (parent, *children):
        assert_valid(path)
    for path in children:
        last = [e["message"] for e in entries(path) if e["type"] == "message"][-1]
        assert last["stopReason"] == "aborted"
        assert '"kind":"run_aborted","by":"parent"' in path.read_text("utf-8")
        assert len(session_info(path).user_messages) == 1
    async with await create_agent_session(session_file=parent) as again:
        await again.prompt("Go on")
        # What was meant for the end of the first prompt.
        assert again.last_assistant_text == "Done"


async def test_one_that_does_not_stop_is_given_up_and_counts_once(
    server: FakeServer,
) -> None:
    clinging = asyncio.Event()
    release = asyncio.Event()

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def cling() -> str:
            """Does not stop."""
            clinging.set()
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    continue
            return "late"

    delegate(server, "Cling")
    server.reply(*anthropic_tools(("cling", {})), to="Cling")
    async with await create_agent_session(extensions=[extension, ON]) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await clinging.wait()
        await session.abort()
        await prompt
        assert outcomes(session)[0]["isError"]
        assert session.usage["totalTokens"] == 2 * PER_REPLY
        release.set()
    assert session.usage["totalTokens"] == 2 * PER_REPLY
    parent, (child,) = files()
    assert_valid(parent)
    assert_valid(child)
    usages = [e for e in entries(parent) if e["type"] == "usage"]
    assert len(usages) == 1


async def test_an_interrupt_closes_the_dialog(server: FakeServer) -> None:
    put("gate.py", GATE)
    delegate(server, "Clean")
    server.reply(*anthropic_tools(("bash", {"command": "rm -rf x"})), to="Clean")
    user = User()
    async with await create_agent_session(
        extensions=["gate.py", ON], ui=user
    ) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await user.asked.wait()
        await session.abort()
        await prompt
        assert user.open == 0
        child = entries(Path(started(session)[0]["file"]))
    (dialog,) = (e["data"] for e in child if e.get("data", {}).get("kind") == "dialog")
    assert dialog["outcome"] == "ended"


def test_both_files_name_each_other_after_a_kill(server: FakeServer) -> None:
    barrier = Barrier()
    delegate(server, "Look")
    server.reply(*anthropic_reply(barrier), to="Look")
    with subprocess.Popen([PPI, "-e", ON, "-p", "Go"]) as process:
        assert barrier.reached.wait(10)
        process.send_signal(signal.SIGKILL)
    parent, (child,) = files()
    header = entries(child)[0]
    assert header["parentSession"] == str(parent)
    (link,) = links(entries(parent))
    assert (link["id"], link["file"]) == (header["id"], str(child))
    with opened("-e", ON, "--session", str(parent)) as window:
        window.send("/agents")
        window.wait("general #1 · stopped without a result")


# In the terminal


def test_what_the_terminal_shows(server: FakeServer) -> None:
    agent_file(mine(), "scout")
    task = "Look into every single corner of this rather large project, please"
    calls = [
        ("subagent", {"agent": "scout", "task": task}),
        ("subagent", {"agent": "scout", "task": "Wait"}),
    ]
    barrier = Barrier()
    server.reply(*anthropic_tools(*calls), to="Go")
    server.reply(*anthropic_reply(barrier, "Did wait"), to="Wait")
    server.reply(
        *anthropic_tools(("bash", {"command": "touch began; sleep 60"})), to="Look"
    )
    with opened("-e", ON, columns=80) as window:
        window.send("/agents")
        window.wait("This session has no sub-agents.")
        window.send("Go")
        window.wait("bash touch began; sleep 60")
        window.wait("task=Wait: #2 thinking")
        window.send("/agents")
        window.wait("scout #2 · running")
        window.type("\x03")
        window.wait("Interrupted.")
        window.wait_until_idle()
        window.send("/agents")
        window.wait("scout #1 · aborted · anthropic/claude-opus-5-6")
    parent, children = files()
    server.reply(*anthropic_reply("Did it"), to="Look")
    calls = [("subagent", {"agent": "scout", "task": "Look again"})]
    server.reply(*anthropic_tools(*calls, first_id=5), to="Go")
    server.reply(*anthropic_reply("Done"), to="Go")
    with opened("-e", ON, "-c") as window:
        window.send("/agents")
        shown = window.wait("scout #2 · aborted")
        for path in children:
            assert path.name[-20:] in shown.replace("\n", "")
        window.send("More")
        window.wait("Done")
        window.wait_until_idle()
        window.send("/agents")
        window.wait("scout #3 · done")
    assert [info.path for info in list_sessions()] == [parent]


# What it needs of the public API


async def test_a_tool_can_report_a_failure_with_details(server: FakeServer) -> None:
    seen: list[object] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def fail(ctx: ToolContext) -> ToolResult:
            """Fail."""
            return {
                "content": [{"type": "text", "text": "No"}],
                "details": {"code": 7},
                "isError": True,
            }

        @pi.on("tool_result")
        def look(event: Any, ctx: ExtensionContext) -> None:
            seen.append(event["isError"])

    server.reply(*anthropic_tools(("fail", {})))
    server.reply(*anthropic_reply("OK"))
    async with await create_agent_session(extensions=[extension]) as session:
        ends = []
        session.subscribe(
            lambda e: ends.append(e) if e["type"] == "tool_execution_end" else None
        )
        await session.prompt("Hi")
        (result,) = (m for m in session.messages if m["role"] == "toolResult")
    assert (result["isError"], result["details"], seen) == (True, {"code": 7}, [True])
    assert ends[0]["isError"]
    assert "isError" not in ends[0]["result"]
    assert server.requests[1].body["messages"][-1]["content"][0]["is_error"] is True


def test_truncate_output() -> None:
    assert truncate_output("a\nb", "x") == "a\nb"
    assert truncate_output("a\n" * 3000, "").endswith(
        "\n\n[Showing lines 1001-3000 of 3000.]"
    )
    long = truncate_output("\ud83d" + "é" * 30_000, "The rest is lost.")
    assert long.endswith("é\n\n[Showing last 50.0KB of line 1. The rest is lost.]")
    assert list(Path(os.environ["TMPDIR"]).iterdir()) == []


def test_read_front_matter() -> None:
    path = put("a.md", "---\none: x\ntwo: [a, b]\nthree: {}\nfour: 1\n---\n\nBody\n")
    fields, body = read_front_matter(path, ["one", "two", "three", "five"])
    assert fields == {"one": "x", "two": ["a", "b"], "three": None}
    assert body == "Body"
    with pytest.raises(PpiError, match=r"Could not use none\.md: No such file"):
        read_front_matter("none.md", ["one"])
