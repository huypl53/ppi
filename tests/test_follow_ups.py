"""The built-in extension `subagent`: follow-ups to a sub-agent that has ended."""

import asyncio
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply, anthropic_tools
from test_background import alive as alive  # noqa: PLC0414, a fixture
from test_background_agents import Call, bash, script, told
from test_builtin import GATE, entries, put, results, settings
from test_child_builtins import CALL, FIRST, MODELS, OVERLOADED, SECOND
from test_cli import PPI, run
from test_extension_events import until
from test_extension_ui import User
from test_subagent import (
    ON,
    PER_REPLY,
    agent_file,
    assert_valid,
    files,
    in_child,
    left,
    listed,
    mine,
    outcomes,
    started,
)
from test_tools import LINGER, Alive

from ppi import (
    AgentSession,
    ExtensionAPI,
    ExtensionContext,
    PpiError,
    SessionStartEvent,
    create_agent_session,
)

USED_UP = "is used up. A call without follow_up_to starts a new one."


def new(task: str, agent: str = "general", **more: Any) -> Call:
    return "subagent", {"agent": agent, "task": task, **more}


def ask(number: int, task: str, agent: str = "general", **more: Any) -> Call:
    return new(task, agent, follow_up_to=number, **more)


def asked_of(server: FakeServer, task: str) -> list[str]:
    """The requests of the sub-agent whose first task this was."""
    return [
        text
        for request in server.requests
        if task in json.dumps((request.body["messages"])[0])
        and (text := json.dumps(request.body["messages"]))
    ]


async def with_agents(*extensions: Any, **options: Any) -> AgentSession:
    return await create_agent_session(extensions=[*extensions, ON], **options)


def spent(path: Path) -> int:
    """What the file of a session says that its own requests used."""
    return sum(
        entry["message"]["usage"]["totalTokens"]
        for entry in entries(path)
        if entry["type"] == "message" and "usage" in entry["message"]
    )


# What a follow-up is


def test_it_remembers_and_a_new_one_does_not(server: FakeServer) -> None:
    script(server, "Remember plum", "I will", "It is plum")
    script(server, "Which word", "What word?")
    script(
        server,
        "Go",
        new("Remember plum"),
        ask(1, "Which word was it?"),
        new("Which word was it?"),
        "Done",
    )
    result = run("-e", ON, "--usage", "-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n"), result.stderr
    first, second = asked_of(server, "Remember plum")
    assert "Which word" not in first
    assert "I will" in second and "Which word was it?" in second
    (other,) = asked_of(server, "Which word")
    assert "plum" not in other
    parent, children = files()
    assert len(children) == 2
    for path in (parent, *children):
        assert_valid(path)
    answers = [
        entry["message"]["content"][0]["text"]
        for entry in entries(parent)
        if entry.get("message", {}).get("role") == "toolResult"
    ]
    assert answers == [
        "I will" + left(1),
        "It is plum" + left(1, 2),
        "What word?" + left(2),
    ]
    usages = [
        e["usage"]["totalTokens"] for e in entries(parent) if e["type"] == "usage"
    ]
    assert usages == [PER_REPLY] * 3
    assert sum(usages) == sum(map(spent, children))
    # Four of the parent and three of the sub-agents.
    assert f"{7 * 15} output" in result.stderr


async def test_the_fourth_is_refused_without_a_request(server: FakeServer) -> None:
    script(server, "Read", *(f"Answer {number}" for number in range(5)))
    calls = [ask(1, f"Why {number}?") for number in range(4)]
    script(server, "Go", new("Read"), *calls, "Done")
    user = User()
    async with await with_agents(ui=user) as session:
        await session.prompt("Go")
        *_, third, fourth = results(session)
        assert third == f"Answer 3\n\n[sub-agent #1 {USED_UP}]"
        assert results(session)[2].endswith(left(1, 1))
        assert "Sub-agent #1 cannot be continued. It is used up." in fourth
        assert "A call without follow_up_to starts a new one." in fourth
        assert outcomes(session)[-1]["isError"]
        assert len(asked_of(server, "Read")) == 4
        # Each counts once, and the list has the totals in one entry.
        assert session.usage["totalTokens"] == (6 + 4) * PER_REPLY
        list_ = await listed(session, user)
        assert len(started(session)) == 1
    assert list_.count("general #1 · done") == 1 == list_.count("general")
    assert f"{4 * PER_REPLY} tokens" in list_ and "· 3 follow-ups" in list_
    parent, (child,) = files()
    assert spent(child) == 4 * PER_REPLY
    assert sum(
        e["usage"]["totalTokens"] for e in entries(parent) if e["type"] == "usage"
    ) == spent(child)


async def test_several_of_one_reply(server: FakeServer) -> None:
    """Those to one run in the order of the calls, and those to others beside them."""
    first, other = Barrier(), Barrier()
    script(server, "One", "1")
    server.reply(*anthropic_reply(first, "1a"), to="One")
    script(server, "One", "1b")
    script(server, "Two", "2")
    server.reply(*anthropic_reply(other, "2a"), to="Two")
    calls = [ask(1, "A?"), ask(1, "B?"), ask(2, "C?")]
    server.reply(*anthropic_tools(new("One"), new("Two")), to="Go")
    server.reply(*anthropic_tools(*calls, first_id=5), to="Go")
    script(server, "Go", "Done")
    async with await with_agents() as session:
        # So that #1 has the first task.
        prompt = asyncio.create_task(session.prompt("Go"))
        await until(lambda: first.reached.is_set() and other.reached.is_set())
        await asyncio.sleep(0.1)
        assert len(asked_of(server, "One")) == 2
        other.release()
        first.release()
        await prompt
        assert results(session)[2:] == [
            "1a" + left(1, 2),
            "1b" + left(1, 1),
            "2a" + left(2, 2),
        ]
    _, second, third = asked_of(server, "One")
    assert "B?" not in second
    assert third.index("A?") < third.index("1a") < third.index("B?")


async def test_the_turn_comes_before_the_place(server: FakeServer) -> None:
    """More follow-ups to one than there are places, while others take these."""
    tasks = [f"Task {number}" for number in range(6)]
    script(server, "One", "1", "1a", "1b", "1c")
    for task in tasks:
        script(server, task, f"Did {task}")
    server.reply(*anthropic_tools(new("One")), to="Go")
    calls = [
        *map(new, tasks[:3]),
        *(ask(1, f"{name}?") for name in "ABC"),
        *map(new, tasks[3:]),
    ]
    server.reply(*anthropic_tools(*calls, first_id=5), to="Go")
    script(server, "Go", "Done")
    async with await with_agents() as session:
        async with asyncio.timeout(20):
            await session.prompt("Go")
        texts = results(session)
        assert texts[4:7] == [
            "1a" + left(1, 2),
            "1b" + left(1, 1),
            f"1c\n\n[sub-agent #1 {USED_UP}]",
        ]
        others = [text.partition("\n")[0] for text in (*texts[1:4], *texts[7:])]
        assert others == [f"Did {task}" for task in tasks]


async def test_an_interrupt_ends_those_that_work_and_that_wait(
    server: FakeServer, alive: Alive
) -> None:
    tasks = [f"Task {number}" for number in range(4)]
    barriers = [Barrier() for _ in tasks]
    script(server, "One", "1", bash(f"{LINGER} wait"))
    script(server, "Two", "2")
    for task, barrier in zip(tasks, barriers, strict=True):
        server.reply(*anthropic_reply(barrier, "Late"), to=task)
    server.reply(*anthropic_tools(new("One")), to="Go")
    server.reply(*anthropic_tools(new("Two"), first_id=1), to="Go")
    calls = [ask(1, "A?"), ask(1, "B?"), *map(new, tasks), ask(2, "C?")]
    server.reply(*anthropic_tools(*calls, first_id=5), to="Go")
    script(server, "Go", ask(1, "Again?"), ask(2, "Again?"), "Done")
    async with await with_agents() as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await until(lambda: all(barrier.reached.is_set() for barrier in barriers[:3]))
        await until(alive.is_up)
        began = time.monotonic()
        await session.abort()
        await prompt
        assert time.monotonic() - began < 4
        assert alive.is_gone()
        states = [one["details"]["status"] for one in outcomes(session)[2:]]
        assert states == ["aborted"] * 7
        texts = results(session)[2:]
        assert texts[0].startswith("The sub-agent failed. It was interrupted.")
        waited = "The follow-up did not start. It was interrupted."
        assert texts[1] == texts[-1] == waited
        script(server, "Two", "2a")
        await session.prompt("Go on")
        # What was interrupted is closed. The other one had not begun.
        assert (
            "It was stopped, so it is closed. Those that can be: #2"
            in (results(session)[-2])
        )
        assert results(session)[-1] == "2a" + left(2, 2)
        parent, children = files()
        assert session.usage["totalTokens"] == spent(parent) + sum(map(spent, children))


async def test_why_one_cannot_be_continued(server: FakeServer) -> None:
    agent_file(mine(), "scout")
    script(server, "Look", "OK")
    script(server, "Fail")
    server.reply("No", status=400, content_type="text/plain", to="Fail")
    script(
        server,
        "Go",
        new("Look", "scout"),
        new("Fail"),
        [
            ask(7, "Why?"),
            ask(1, "Why?"),
            ask(1, "Why?", "odd"),
            ask(1, " ", "scout"),
            ask(2, "Why?"),
        ],
        "Done",
    )
    async with await with_agents() as session:
        await session.prompt("Go")
        unknown, other, odd, empty, failed = results(session)[2:]
        assert len(server.requests) == 6
    assert "This session has none with that number. Those that can be: #1." in unknown
    assert "Sub-agent #1 is of the agent 'scout', not 'general'." in other
    assert "Sub-agent #1 is of the agent 'scout', not 'odd'." in odd
    assert empty.startswith("The task is empty.")
    assert "this one has not. Those that can be: #1." in failed


async def test_after_a_reload_or_in_a_continued_session(server: FakeServer) -> None:
    script(server, "Look", "OK")
    script(server, "Go", new("Look"), "Done", ask(1, "Why?"), "Done")
    async with await with_agents() as session:
        await session.prompt("Go")
        await session.reload()
        await session.prompt("Ask")
        texts = results(session)[-1:]
    script(server, "Go", ask(1, "Why?"), "Done")
    async with await with_agents(session_file=session.session_file) as session:
        await session.prompt("Ask")
        texts.append(results(session)[-1])
    for text in texts:
        assert "closed when the session was continued or reloaded" in text
        assert "Those that can be: none." in text
    assert len(asked_of(server, "Look")) == 1


async def test_after_a_compaction_of_the_parent(server: FakeServer) -> None:
    script(server, "Look", "OK")
    script(server, "Go", new("Look"), "Done")
    keep: dict[str, object] = {"compaction": {"keepRecentTokens": 1}}
    async with await with_agents(settings=keep) as session:
        await session.prompt("Go")
        server.reply(*anthropic_reply("The summary"))
        await session.compact()
        # Only now, because the summary is asked for with the name of the task.
        script(server, "Look", "Because")
        server.reply(*anthropic_tools(ask(1, "Why?"), first_id=5))
        server.reply(*anthropic_reply("Done"))
        await session.prompt("Ask")
        assert results(session)[-1] == "Because" + left(1, 2)


async def test_an_unsaved_parent_leaves_no_files(server: FakeServer) -> None:
    script(server, "Look", "OK", "Because")
    script(server, "Go", new("Look"), ask(1, "/why"), "Done")
    async with await with_agents(persist=False) as session:
        await session.prompt("Go")
        assert results(session)[-1] == "Because" + left(1, 2)
        assert session.usage["totalTokens"] == 5 * PER_REPLY
    assert not (Path.home() / ".ppi").exists()
    assert os.listdir(os.environ["TMPDIR"]) == []


async def test_a_failure_before_an_answer_does_not_count(
    server: FakeServer, no_retries: None
) -> None:
    script(server, "Look", "OK")
    server.reply("Busy", status=529, to="Look")
    script(server, "Look", bash("echo"))
    server.reply("Busy", status=529, to="Look")
    script(server, "Look", "Because")
    script(server, "Go", new("Look"), *[ask(1, "Why?")] * 3, "Done")
    async with await with_agents() as session:
        await session.prompt("Go")
        _, early, late, last = results(session)
        details = [one["details"] for one in outcomes(session)]
    assert "Busy" in early and early.endswith(left(1, 3))
    assert "Busy" in late and late.endswith(left(1, 2))
    # The first one failed at once, and the second one after an answer.
    assert last == "Because" + left(1, 1)
    assert [one.get("followUps") for one in details] == [None, None, 1, 2]


async def test_a_dialog_of_a_follow_up_reaches_the_user(server: FakeServer) -> None:
    put("gate.py", GATE)
    script(server, "Look", "OK", bash("echo rm -rf"), "Did it")
    script(server, "Go", new("Look"), "Done", ask(1, "Clean"), "Done")
    user = User(True)
    async with await with_agents("gate.py", ui=user) as session:
        await session.prompt("Go")
        # The dialogs of the first run are over.
        await session.prompt("Ask")
        assert results(session)[-1] == "Did it" + left(1, 2)
    assert ('[sub-agent general #1 "Clean"] Allow it?', "") in user.seen


# How many stay open


async def test_only_eight_idle_ones_stay_open(server: FakeServer) -> None:
    ended: list[str] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_shutdown")
        def end(event: Any, ctx: ExtensionContext) -> None:
            if in_child(pi):
                ended.append(str(ctx.session.id))

    tasks = [f"Task {number}." for number in range(1, 11)]
    for task in tasks:
        script(server, task, "OK", "Because")
    script(
        server,
        "Go",
        *map(new, tasks[:8]),
        # So #2 is the one unused for longest.
        ask(1, "Why?"),
        *map(new, tasks[8:]),
        ask(2, "Why?"),
        ask(10, "Why?"),
        "Done",
    )
    async with await with_agents(extension) as session:
        await session.prompt("Go")
        *_, closed, last = results(session)
        assert "because only 8 stay open" in closed
        assert "Those that can be: #1, #4, #5, #6, #7, #8, #9, #10." in closed
        assert last == "Because" + left(10, 2)
        ids = [one["id"] for one in started(session)]
        assert ended == ids[1:3]
        parent, children = files()
        assert session.usage["totalTokens"] == spent(parent) + sum(map(spent, children))
        began = time.monotonic()
    assert time.monotonic() - began < 1
    assert sorted(ended) == sorted(ids)


async def test_one_whose_extension_goes_on_by_itself_is_closed(
    server: FakeServer,
) -> None:
    """Nobody would check what it may do then."""
    go_on = asyncio.Event()

    def extension(pi: ExtensionAPI) -> None:
        async def wait() -> None:
            await go_on.wait()
            pi.send_user_message("Go on by yourself")

        @pi.on("session_start")
        def start(event: SessionStartEvent, ctx: ExtensionContext) -> None:
            if in_child(pi):
                tasks.append(asyncio.create_task(wait()))

    tasks: list[asyncio.Task[None]] = []
    script(server, "Look", "OK", bash("touch made"))
    script(server, "Go", new("Look"), "Done", ask(1, "Why?"), "Done")
    async with await with_agents(extension) as session:
        await session.prompt("Go")
        go_on.set()
        await tasks[0]
        await until(lambda: not session.has_running_children)
        await session.prompt("Ask")
        assert "one of its extensions went on without a task" in results(session)[-1]
    assert "made" not in os.listdir()


# In the background


async def test_in_the_background(server: FakeServer) -> None:
    barriers = Barrier(), Barrier()
    server.reply(*anthropic_reply(barriers[0], "OK"), to="Look")
    server.reply(*anthropic_reply(barriers[1], "Because"), to="Look")
    script(server, "Look", "Since then")
    script(server, "Go", new("Look", background=True), ask(1, "Early"), "Wait")
    async with await with_agents() as session:
        await session.prompt("Go")
        early = results(session)[-1]
        assert early.startswith("Sub-agent #1 still runs in the background.")
        script(server, "Go", ask(1, "Why?", background=True), ask(1, "Now?"), "Wait")
        barriers[0].release()
        await until(barriers[1].reached.is_set)
        await until(lambda: len(results(session)) == 4)
        *_, given, busy = results(session)
        assert given.startswith("Gave the follow-up to sub-agent #1 in the background.")
        assert busy.startswith("Sub-agent #1 still runs in the background.")
        await session.wait_for_idle()
        script(server, "Go", ask(1, "And?"), "Done")
        barriers[1].release()
        await until(lambda: session.last_assistant_text == "Done")
        await session.wait_for_idle()
        assert results(session)[-1] == "Since then" + left(1, 1)
        first, second = told(session.messages)
        assert first.endswith("has finished: Look\n\nOK" + left(1))
        assert second.endswith("has finished: Why?\n\nBecause" + left(1, 2))
        parent, (child,) = files()
        assert session.usage["totalTokens"] == spent(parent) + spent(child)
        assert spent(child) == 3 * PER_REPLY


async def test_one_that_is_stopped_in_a_follow_up_is_closed(
    server: FakeServer, alive: Alive
) -> None:
    script(server, "Look", "OK", bash(f"{LINGER} touch up; wait"))
    wait = bash("until [ -e up ]; do sleep 0.02; done")
    script(
        server,
        "Go",
        new("Look"),
        ask(1, "Why?", background=True),
        wait,
        ("subagent_stop", {"number": 1}),
        ask(1, "Why?"),
        "Done",
    )
    async with await with_agents() as session:
        await session.prompt("Go")
        await until(alive.is_gone)
        assert "It was stopped, so it is closed." in results(session)[-1]
        assert not told(session.messages)


# The number of follow-ups


def test_settings_and_agent_files_choose_the_number(server: FakeServer) -> None:
    agent_file(mine(), "scout", followUps="1")
    agent_file(mine(), "once", followUps="0")
    put(settings(), {"extensions": [ON], "subagentFollowUps": 0})
    for agent in ("scout", "once", "general"):
        script(server, f"For {agent}", "OK")
    calls = [new(f"For {agent}", agent) for agent in ("scout", "once", "general")]
    script(server, "Go", *calls, ask(3, "Why?"), "Done")
    result = run("-p", "Go")
    assert result.returncode == 0, result.stderr
    parent, _ = files()
    scout, once, general, asked = (
        e["message"]["content"][0]["text"]
        for e in entries(parent)
        if e.get("message", {}).get("role") == "toolResult"
    )
    assert scout == "OK" + left(1, 1)
    assert once == general == "OK"
    assert "It is used up." in asked


def test_without_any_the_request_is_as_before(server: FakeServer) -> None:
    put(settings(), {"extensions": [ON], "subagentFollowUps": 0})
    server.reply(*anthropic_reply("Hi"))
    run("-p", "Go")
    (tool,) = (t for t in server.requests[0].body["tools"] if t["name"] == "subagent")
    assert tool["input_schema"]["properties"].keys() == {"agent", "task", "background"}
    assert "follow" not in json.dumps(server.requests[0].body)


@pytest.mark.parametrize("wrong", [-1, 1.5, True, "3", None])
def test_a_wrong_number_is_an_error(server: FakeServer, wrong: object) -> None:
    put(settings(), {"extensions": [ON], "subagentFollowUps": wrong})
    result = run("-p", "Go")
    assert result.returncode == 1
    assert '"subagentFollowUps" in the settings must be a whole number' in result.stderr


@pytest.mark.parametrize("wrong", ["-1", "1.5", "true", '"3"', "many", ""])
async def test_a_wrong_number_in_an_agent_file(server: FakeServer, wrong: str) -> None:
    agent_file(mine(), "scout", followUps=wrong)
    user = User()
    async with await with_agents(ui=user):
        (problem,) = [text for kind, text in user.seen if kind == "warning"]
    assert "scout.md: its followUps is not a whole number from 0" in problem


# What the user has restricted since


def readonly(pi: ExtensionAPI) -> None:
    """The example of docs/reference/child-sessions.md, but `subagent` may run."""
    is_on = False
    is_on = bool(pi.hand_on(lambda: is_on))

    @pi.register_command("readonly")
    def switch(arguments: str, ctx: ExtensionContext) -> None:
        """Block all tools but read"""
        nonlocal is_on
        is_on = arguments != "off"

    @pi.on("tool_call")
    def gate(event: Any, ctx: ExtensionContext) -> Any:
        if is_on and event["toolName"] not in ("read", "subagent"):
            return {"block": True, "reason": "Only read is allowed now."}


def tools_off(pi: ExtensionAPI) -> None:
    @pi.register_command("off")
    def off(arguments: str, ctx: ExtensionContext) -> None:
        """Turn off bash"""
        pi.set_active_tools(["read", "subagent"])


def late_gate(pi: ExtensionAPI) -> None:
    @pi.register_command("late")
    def late(arguments: str, ctx: ExtensionContext) -> None:
        """Register a gate"""
        pi.on("tool_call")(lambda event, ctx: None)


@pytest.mark.parametrize(
    ("extension", "command", "why"),
    [
        (readonly, "/readonly", 'readonly" has changed what it hands on'),
        (tools_off, "/off", 'The tool "bash" of the child session is not active'),
        (late_gate, "/late", "has fewer tool_call handlers"),
    ],
)
async def test_what_was_restricted_since_holds(
    server: FakeServer, extension: Any, command: str, why: str
) -> None:
    script(server, "Look", "OK", bash("touch made"), "Did it")
    script(server, "Go", new("Look"), "Done", ask(1, "Do it"), "Done")
    async with await with_agents(extension) as session:
        await session.prompt("Go")
        await session.prompt(command)
        await session.prompt("Ask")
        refused = results(session)[-1]
        assert "Sub-agent #1 cannot be continued." in refused and why in refused
        assert "A call without follow_up_to starts a new one." in refused
        assert len(asked_of(server, "Look")) == 1
        if extension is readonly:
            # It would have been the same all the time.
            await session.prompt("/readonly off")
            script(server, "Go", ask(1, "Do it"), "Done")
            await session.prompt("Ask")
            assert results(session)[-1] == "Did it" + left(1, 2)
            assert "made" in os.listdir()
        else:
            assert "made" not in os.listdir()


async def test_it_is_checked_after_the_wait(server: FakeServer) -> None:
    """The user can switch the gate on while the follow-up waits for a place."""
    barriers = [Barrier() for _ in range(4)]
    script(server, "Look", "OK", bash("touch made"))
    for number, barrier in enumerate(barriers):
        server.reply(*anthropic_reply(barrier, "OK"), to=f"Task {number}")
    calls = [*(new(f"Task {number}") for number in range(4)), ask(1, "Do it")]
    script(server, "Go", new("Look"), calls, "Done")
    async with await with_agents(readonly) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await until(lambda: all(barrier.reached.is_set() for barrier in barriers))
        await session.prompt("/readonly")
        for barrier in barriers:
            barrier.release()
        await prompt
        assert "has changed what it hands on" in results(session)[-1]
    assert "made" not in os.listdir()


async def test_a_preset_does_not_end_it(server: FakeServer) -> None:
    """Also if that turns off `look`, which the sub-agent has."""
    models = {"models": [{"id": "eyes", "input": ["text", "image"]}, {"id": "plain"}]}
    provider = {"baseUrl": f"{server.url}/v1", **models}
    main = {"model": "anthropic/claude-opus-5-6", "thinking": "low"}
    given: dict[str, object] = {
        "providers": {"local": provider},
        "presets": {
            "split": {**main, "imageModel": "local/eyes"},
            "other": {"model": "anthropic/claude-haiku-5-5", "thinking": "low"},
        },
    }
    script(server, "Look", "OK", "Because", "Late")
    script(server, "Go", new("Look"), "Done", ask(1, "Why?"), "Done")

    def no_look(pi: ExtensionAPI) -> None:
        @pi.register_command("blind")
        def blind(arguments: str, ctx: ExtensionContext) -> None:
            """Turn off look"""
            names = [name for name in pi.get_active_tools() if name != "look"]
            pi.set_active_tools(names)

    async with await with_agents(
        "builtin:presets", no_look, settings=given, flags={"preset": "split"}
    ) as session:
        await session.prompt("Go")
        assert "look" in json.dumps(server.requests[1].body["tools"])
        await session.prompt("/preset other")
        await session.prompt("Ask")
        assert results(session)[-1] == "Because" + left(1, 2)
        # Here somebody else has turned it off, so it counts.
        await session.prompt("/preset split")
        await session.prompt("/blind")
        script(server, "Go", ask(1, "Why?"), "Done")
        await session.prompt("Ask")
        assert 'The tool "look" of the child session' in results(session)[-1]


async def test_check_child_session(server: FakeServer) -> None:
    """For an application, and for an extension that keeps a child session."""
    apis: list[ExtensionAPI] = []

    def keep(pi: ExtensionAPI) -> None:
        apis.append(pi)

    async with (
        await create_agent_session(extensions=[readonly, keep]) as session,
        await create_agent_session() as other,
    ):
        child = await session.create_child_session(tools=["read"])
        apis[0].check_child_session(child)
        await child.reload()
        session.check_child_session(child)
        with pytest.raises(PpiError, match="no open child session of this session"):
            other.check_child_session(child)
        await session.prompt("/readonly")
        for check in (session.check_child_session, apis[0].check_child_session):
            with pytest.raises(PpiError, match=r"readonly.* has changed what it"):
                check(child)
        fresh = await session.create_child_session()
        session.check_child_session(fresh)
        await fresh.close()
        with pytest.raises(PpiError, match="no open child session of this session"):
            session.check_child_session(fresh)


# With other built-in extensions


async def test_after_the_loop_guard_or_with_a_fallback_model(
    server: FakeServer,
) -> None:
    script(server, "Loop", *[CALL] * 5)
    for _ in range(4):
        server.reply(OVERLOADED, status=529, to="Look")
    script(server, "Look", "OK", *[CALL] * 5, "Because")
    script(server, "Go", new("Loop"), ask(1, "Why?"), new("Look"))
    script(server, "Go", ask(2, "Loop"), ask(2, "Why?"), "Done")
    async with await with_agents(
        "builtin:loop_guard", "builtin:fallback", model=FIRST, settings=MODELS
    ) as session:
        await session.prompt("Go")
        looped, asked, found, again, last = results(session)
        assert outcomes(session)[-1]["details"]["model"] == f"anthropic/{SECOND}"
        parent, children = files()
        assert session.usage["totalTokens"] == spent(parent) + sum(map(spent, children))
    assert "Its last call was blocked: The loop guard" in looped
    assert "this one has not" in asked
    assert found == "OK" + left(2)
    # It answered before it was stopped, and the user did not stop it.
    assert "Its last call was blocked: The loop guard" in again
    assert last == "Because" + left(2, 1)


# The end of ppi


@pytest.mark.parametrize("sent", [signal.SIGTERM, signal.SIGINT, None])
def test_idle_ones_do_not_hold_up_the_end(
    server: FakeServer, sent: signal.Signals | None
) -> None:
    tasks = [f"Task {number}." for number in range(8)]
    for task in tasks:
        script(server, task, "OK")
    barrier = Barrier()
    script(server, "Go", *([new(task) for task in tasks[at : at + 4]] for at in (0, 4)))
    server.reply(*anthropic_reply(barrier, "Done"), to="Go")
    with subprocess.Popen(
        [PPI, "-e", ON, "-p", "Go"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        # Shells start jobs in the background with it ignored.
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
    ) as process:
        assert barrier.reached.wait(20)
        began = time.monotonic()
        if sent:
            process.send_signal(sent)
        else:
            barrier.release()
        process.wait(10)
        assert time.monotonic() - began < 1.5
    parent, children = files()
    assert len(children) == 8
    for path in (parent, *children):
        assert_valid(path)
