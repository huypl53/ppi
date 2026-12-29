"""The built-in extension `subagent`: those that run in the background, and their end."""

import asyncio
import json
import signal
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply, anthropic_tools
from test_background import alive as alive  # noqa: PLC0414, a fixture
from test_builtin import GATE, entries, put, settings, tool_names
from test_cli import PPI, run
from test_extension_events import until
from test_extension_ui import User
from test_interactive import CTRL_C, opened
from test_subagent import (
    ON,
    PER_REPLY,
    agent_file,
    assert_valid,
    declared,
    files,
    left,
    listed,
    mine,
    started,
)
from test_tools import LINGER, Alive

from ppi import (
    AgentSession,
    ExtensionAPI,
    ExtensionContext,
    InterruptEvent,
    ToolContext,
    create_agent_session,
    load_settings,
)

type Call = tuple[str, dict[str, Any]]

HANG = f"{LINGER} wait"


def hand(task: str, agent: str = "general", **more: Any) -> Call:
    return "subagent", {"agent": agent, "task": task, "background": True, **more}


def bash(command: str) -> Call:
    return "bash", {"command": command}


def script(server: FakeServer, to: str, *answers: Call | list[Call] | str) -> None:
    """What the model says in the conversation that began with this text."""
    for number, answer in enumerate(answers):
        if isinstance(answer, str):
            server.reply(*anthropic_reply(answer), to=to)
        else:
            calls = answer if isinstance(answer, list) else [answer]
            server.reply(*anthropic_tools(*calls, first_id=number * 10), to=to)


def told(messages: list[Any]) -> list[str]:
    """What the model was told without having asked."""
    return [m["content"][0]["text"] for m in messages if m.get("customType") == ON]


def saved() -> list[str]:
    """What the file of the parent says it was told. All files must be valid."""
    parent, children = files()
    for path in (parent, *children):
        assert_valid(path)
    return told([e for e in entries(parent) if e["type"] == "custom_message"])


def results(session: AgentSession) -> list[str]:
    return [
        m["content"][0]["text"]
        for m in session.messages
        if m["role"] == "toolResult" and m["content"][0]["type"] == "text"
    ]


async def with_agents(**options: Any) -> AgentSession:
    return await create_agent_session(extensions=[ON], **options)


# What the model is told


async def test_the_answer_comes_by_itself_after_another_one(server: FakeServer) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply(barrier, "Found it"), to="Look")
    script(server, "Go", hand("Look"), "Started", "Other", "Saw it")
    async with await with_agents() as session:
        await session.prompt("Go")
        await session.prompt("Something else")
        assert session.last_assistant_text == "Other"
        assert not told(session.messages)
        barrier.release()
        await until(lambda: session.last_assistant_text == "Saw it")
        await session.wait_for_idle()
        assert results(session)[0].startswith("Started sub-agent #1 in the background.")
        # Those of the parent, and the one of the sub-agent.
        assert session.usage["totalTokens"] == 5 * PER_REPLY
        roles = [m["role"] for m in session.messages if m["role"] != "system"]
        assert roles == [
            *("user", "assistant", "toolResult", "assistant"),
            *("user", "assistant", "custom", "assistant"),
        ]
    (message,) = saved()
    assert "not from the user" in message
    assert message.endswith(
        "Sub-agent #1 (general) has finished: Look\n\nFound it" + left(1)
    )


async def test_the_answer_comes_between_two_tool_calls(server: FakeServer) -> None:
    script(server, "Look", "Found it")
    script(server, "Go", hand("Look"), bash("sleep 0.7"), "Saw it")
    async with await with_agents() as session:
        await session.prompt("Go")
        assert len(told(session.messages)) == 1
        assert "Found it" in json.dumps(server.requests[-1].body)
    assert len(server.requests) == 4


async def test_each_one_is_told_of_once_with_its_number(server: FakeServer) -> None:
    barriers = {"First": Barrier(), "Second": Barrier()}
    for task, barrier in barriers.items():
        server.reply(*anthropic_reply(barrier, f"{task} answer"), to=task)
    script(server, "Go", [hand("First"), hand("Second")], "Started", "One", "Two")
    async with await with_agents() as session:
        await session.prompt("Go")
        barriers["Second"].release()
        await until(lambda: session.last_assistant_text == "One")
        barriers["First"].release()
        await until(lambda: session.last_assistant_text == "Two")
        await session.wait_for_idle()
    second, first = saved()
    assert "Sub-agent #2 (general) has finished: Second\n\nSecond answer" in second
    assert "Sub-agent #1 (general) has finished: First\n\nFirst answer" in first


async def test_the_cause_of_a_failure(server: FakeServer) -> None:
    server.reply("No tokens left", status=400, to="Look")
    script(server, "Go", hand("Look"), bash("sleep 0.5"), "Oh")
    async with await with_agents() as session:
        await session.prompt("Go")
    (message,) = saved()
    assert "Sub-agent #1 (general) has failed: Look" in message
    assert "No tokens left" in message


async def test_one_that_does_not_start(server: FakeServer) -> None:
    agent_file(mine(), "scout", model="nobody/none")
    script(server, "Go", hand("Look", "scout"), bash("sleep 0.5"), "Oh")
    user = User()
    async with await with_agents(ui=user) as session:
        await session.prompt("Go")
        assert "scout #1 · did not start" in await listed(session, user)
    (message,) = saved()
    assert "The sub-agent did not start." in message
    assert "asks for the model nobody/none" in message


async def test_the_model_can_stop_one(server: FakeServer, alive: Alive) -> None:
    stop = ("subagent_stop", {"number": 1})
    script(server, "Look", bash(f"{LINGER} touch up; wait"))
    until_up = bash("until [ -e up ]; do sleep 0.02; done")
    script(server, "Go", hand("Look"), until_up, stop, stop, "Stopped")
    async with await with_agents() as session:
        await session.prompt("Go")
        await asyncio.to_thread(alive.wait_until_gone)
        await asyncio.sleep(0.2)
        await session.wait_for_idle()
        assert session.last_assistant_text == "Stopped"
        _, _, stopped, again = results(session)
    assert "Sub-agent #1 (general) was stopped: Look" in stopped
    assert again == stopped
    # The result has said it.
    assert not saved()


async def test_an_unknown_number(server: FakeServer) -> None:
    script(server, "Go", ("subagent_stop", {"number": 7}), "Oh")
    async with await with_agents() as session:
        await session.prompt("Go")
        assert "There is no sub-agent #7 in the background" in results(session)[0]


# The limit


async def test_the_limit_counts_both_kinds(server: FakeServer) -> None:
    barriers = {f"Task {number}": Barrier() for number in range(1, 6)}
    for task, barrier in barriers.items():
        server.reply(*anthropic_reply(barrier, "OK"), to=task)
    several = [hand(f"Task {number}") for number in (1, 2, 3)]
    waited_for = [hand(f"Task {number}", background=False) for number in (4, 5)]
    script(server, "Go", [*several, *waited_for], "Both", *["Seen"] * 3)
    user = User()

    def reached() -> int:
        return sum(barrier.reached.is_set() for barrier in barriers.values())

    async with await with_agents(ui=user) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await until(lambda: reached() == 4)
        await asyncio.sleep(0.2)
        assert reached() == 4
        for barrier in barriers.values():
            barrier.release()
        await prompt
        await until(lambda: len(told(session.messages)) == 3)
        await session.wait_for_idle()


async def test_one_that_waits_is_listed_and_can_be_stopped(server: FakeServer) -> None:
    barriers = [Barrier() for _ in range(4)]
    for number, barrier in enumerate(barriers):
        server.reply(*anthropic_reply(barrier, "OK"), to=f"Task {number}")
    calls = [hand(f"Task {number}") for number in range(5)]
    script(server, "Go", calls, "Started", "Oh")
    user = User()
    async with await with_agents(ui=user) as session:
        await session.prompt("Go")
        await until(lambda: all(barrier.reached.is_set() for barrier in barriers))
        assert "general #5 · waiting for another to end" in await listed(session, user)
        await session.abort()
        assert len(told(session.messages)) == 5
        assert "general #5 · did not start" in await listed(session, user)
    assert len(saved()) == 5
    assert "Task 4" not in {str(request.body) for request in server.requests[1:]}


# Interrupts


async def test_abort_stops_them_without_a_run(server: FakeServer, alive: Alive) -> None:
    script(server, "Look", bash(HANG))
    script(server, "Go", hand("Look"), "Started", "I know")
    async with await with_agents() as session:
        await session.prompt("Go")
        await asyncio.to_thread(alive.wait_until_up)
        assert session.is_idle
        assert session.has_running_children
        await session.abort()
        assert not session.has_running_children
        await asyncio.to_thread(alive.wait_until_gone)
        assert session.last_assistant_text == "Started"
        await session.prompt("And now?")
        assert session.last_assistant_text == "I know"
        assert "was stopped by the user" in json.dumps(server.requests[-1].body)
    (message,) = saved()
    assert "Sub-agent #1 (general) was stopped by the user: Look" in message


async def test_an_interrupt_during_a_run_stops_all(
    server: FakeServer, alive: Alive
) -> None:
    script(server, "Look", bash(HANG))
    script(server, "Go", hand("Look"), bash("touch up; sleep 100"), "I know")
    async with await with_agents() as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await asyncio.to_thread(alive.wait_until_up)
        await until(Path("up").exists)
        prompt.cancel()
        with pytest.raises(asyncio.CancelledError):
            await prompt
        await asyncio.to_thread(alive.wait_until_gone)
        await until(lambda: not session.has_running_children)
        await session.prompt("And now?")
        assert session.last_assistant_text == "I know"
    (message,) = saved()
    assert "was stopped by the user" in message


def test_ctrl_c_in_the_terminal(server: FakeServer, alive: Alive) -> None:
    script(server, "Look", bash(HANG))
    script(server, "Go", hand("Look"), "Started", "I know")
    with opened("-e", ON) as window:
        window.send("Go")
        window.wait("1 background sub-agent")
        window.wait_for(alive.is_up)
        window.wait_until_idle()
        # One too many must not leave.
        window.type(CTRL_C)
        window.type(CTRL_C)
        window.wait_for(alive.is_gone)
        window.wait("Sub-agent #1 (general) was stopped by the user")
        window.wait(lambda text: "1 background sub-agent" not in text)
        window.send("And now?")
        window.wait("I know")
        window.type("\x04")
        assert window.leave() == 0
    assert len(saved()) == 1


async def test_the_interrupt_event(server: FakeServer) -> None:
    seen = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("interrupt")
        def interrupted(event: InterruptEvent, ctx: ExtensionContext) -> None:
            seen.append(event["type"])

        @pi.register_tool
        def give_up(ctx: ToolContext) -> str:
            """Stop"""
            ctx.abort()
            return "OK"

    server.reply(*anthropic_tools(("give_up", {})))
    server.reply(*anthropic_reply(Barrier()))
    async with await create_agent_session(extensions=[extension]) as session:
        await session.prompt("Go")
        assert not seen
        prompt = asyncio.create_task(session.prompt("Again"))
        await until(lambda: len(server.requests) == 2)
        await session.abort()
        await prompt
        assert seen == ["interrupt"]
        await session.abort()
        assert seen == ["interrupt"] * 2
    assert seen == ["interrupt"] * 2


# The end of the session


def test_ctrl_d_ends_it(server: FakeServer, alive: Alive) -> None:
    script(server, "Look", bash(HANG))
    script(server, "Go", hand("Look"), "Started")
    with opened("-e", ON) as window:
        window.send("Go")
        window.wait("1 background sub-agent")
        window.wait_for(alive.is_up)
        window.wait_until_idle()
        window.type("\x04")
        assert window.leave() == 0
        alive.wait_until_gone()
    (message,) = saved()
    assert "was stopped, because the session ended: Look" in message


def test_print_mode_says_what_it_stopped(server: FakeServer, alive: Alive) -> None:
    script(server, "Look", bash(f"{LINGER} touch up; wait"))
    until_up = bash("until [ -e up ]; do sleep 0.02; done")
    script(server, "Go", hand("Look"), until_up, "Bye")
    result = run("-e", ON, "-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Bye\n")
    assert "Sub-agent #1 (general) was stopped, because the session" in result.stderr
    alive.wait_until_gone()
    assert len(saved()) == 1


def test_sigterm_leaves_nothing_behind(server: FakeServer, alive: Alive) -> None:
    script(server, "Look", bash(HANG))
    script(server, "Go", hand("Look"))
    server.reply(*anthropic_reply("Wait", Barrier()), to="Go")
    with subprocess.Popen(
        [PPI, "-e", ON, "-p", "Go"], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as process:
        alive.wait_until_up()
        process.send_signal(signal.SIGTERM)
        _, errors = process.communicate(timeout=20)
    assert process.returncode == 128 + signal.SIGTERM
    alive.wait_until_gone()
    assert b"Sub-agent #1 (general) was stopped" in errors
    assert len(saved()) == 1


async def test_a_reload_stops_them_and_goes_on_counting(
    server: FakeServer, alive: Alive
) -> None:
    script(server, "Look", bash(HANG))
    script(server, "Go", hand("Look"), "Started", hand("More"), bash("sleep 0.5"), "OK")
    script(server, "More", "Found")
    async with await with_agents() as session:
        await session.prompt("Go")
        await asyncio.to_thread(alive.wait_until_up)
        await session.reload()
        await asyncio.to_thread(alive.wait_until_gone)
        assert "because the session was reloaded: Look" in told(session.messages)[0]
        await session.prompt("Again")
        assert "Sub-agent #2 (general) has finished" in told(session.messages)[1]


async def test_an_answer_that_nobody_has_read_yet_is_saved(server: FakeServer) -> None:
    script(server, "Look", "Found it")
    script(server, "Go", hand("Look"), bash("sleep 0.5; touch up; sleep 100"))
    async with await with_agents() as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await until(Path("up").exists)
        await session.abort()
        await prompt
        assert not told(session.messages)
    (message,) = saved()
    assert message.endswith("Found it" + left(1))


# Gates, dialogs and other extensions


async def test_a_gate_blocks_it_there_too(server: FakeServer) -> None:
    put("gate.py", GATE)
    put("precious/file", "x")
    script(server, "Look", bash("rm -rf precious"), "Could not")
    script(server, "Go", hand("Look"), bash("sleep 0.7"), "Oh")
    async with await create_agent_session(extensions=["gate.py", ON]) as session:
        await session.prompt("Go")
        child = entries(Path(started(session)[0]["file"]))
        assert "Could not" in told(session.messages)[0]
    assert Path("precious/file").exists()  # noqa: ASYNC240, nothing else runs
    assert "Blocked: " in json.dumps(child)


async def test_a_gate_can_ask_while_the_parent_is_idle(server: FakeServer) -> None:
    put("gate.py", GATE)
    script(server, "Look", bash("sleep 0.5"), bash("echo rm -rf"), "Did it")
    script(server, "Go", hand("Look"), "Started", "Saw it")
    user = User(True)
    async with await create_agent_session(
        extensions=["gate.py", ON], ui=user
    ) as session:
        await session.prompt("Go")
        assert not user.asked.is_set()
        await until(lambda: session.last_assistant_text == "Saw it")
        assert ('[sub-agent general #1 "Look"] Allow it?', "") in user.seen
        assert "Did it" in told(session.messages)[0]


async def test_together_with_background_jobs(server: FakeServer) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply(barrier, "Found it"), to="Look")
    job = ("bash", {"command": "sleep 100", "background": True})
    script(server, "Go", [hand("Look"), job], "Started", "Saw it")
    user = User()
    async with await create_agent_session(
        extensions=["builtin:background", ON], ui=user
    ) as session:
        await session.prompt("Go")
        agent, command = results(session)
        assert agent.startswith("Started sub-agent #1 in the background.")
        assert command.startswith("Started background job 1.")
        assert ("subagent", "1 background sub-agent") in user.seen
        assert ("background", "1 background job") in user.seen
        await until(barrier.reached.is_set)
        await session.abort()
        # The user may still need the server that a job runs.
        await session.prompt("/jobs")
        assert "Background job 1 is running" in user.seen[-1][1]
        assert "was stopped by the user" in told(session.messages)[0]


async def test_the_status_line_and_the_list(server: FakeServer) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply(barrier, "Found it"), to="Look")
    script(server, "Go", hand("Look"), "Started", "Saw it")
    user = User()
    async with await with_agents(ui=user) as session:
        await session.prompt("Go")
        assert ("subagent", "1 background sub-agent") in user.seen
        await until(barrier.reached.is_set)
        assert "general #1 · running" in await listed(session, user)
        barrier.release()
        await until(lambda: session.last_assistant_text == "Saw it")
        assert ("subagent", None) in user.seen
        assert ("info", "Sub-agent #1 (general) has finished: Look") in user.seen
        assert "general #1 · done" in await listed(session, user)


# The settings and the files of agents


def test_without_the_setting_the_request_is_as_before(server: FakeServer) -> None:
    agent_file(mine(), "scout", background="true")
    for _ in range(2):
        server.reply(*anthropic_reply("Hi"))
    run("-e", ON, "-p", "Go")
    put(settings(), {"backgroundAgents": False})
    run("-e", ON, "-p", "Go")
    assert tool_names(server, 0) == [*tool_names(server, 1), "subagent_stop"]
    assert "scout: Is scout. (always in the background)" in declared(server)
    before, after = (
        next(t for t in request.body["tools"] if t["name"] == "subagent")
        for request in server.requests
    )
    assert before["input_schema"]["properties"].pop("background")
    assert after["input_schema"] == before["input_schema"]
    assert after["input_schema"]["properties"].keys() == {
        *("agent", "task", "follow_up_to")
    }
    assert "background" not in json.dumps(server.requests[1].body)


async def test_the_model_waits_if_the_setting_is_off(server: FakeServer) -> None:
    put(settings(), {"backgroundAgents": False})
    agent_file(mine(), "scout", background="true")
    script(server, "Look", "Found it")
    script(server, "Go", ("subagent", {"agent": "scout", "task": "Look"}), "Done")
    async with await with_agents(settings=load_settings()) as session:
        await session.prompt("Go")
        assert results(session) == ["Found it" + left(1)]


async def test_the_model_waits_without_the_choice(server: FakeServer) -> None:
    script(server, "Look", "Found it")
    script(server, "Go", ("subagent", {"agent": "general", "task": "Look"}), "Done")
    async with await with_agents() as session:
        await session.prompt("Go")
        assert results(session) == ["Found it" + left(1)]
    assert not saved()


def test_a_wrong_setting_is_an_error(server: FakeServer) -> None:
    put(settings(), {"extensions": [ON], "backgroundAgents": "no"})
    result = run("-p", "Go")
    assert result.returncode == 1
    assert '"backgroundAgents" in the settings must be true or false' in result.stderr


async def test_an_agent_that_always_runs_there(server: FakeServer) -> None:
    agent_file(mine(), "scout", background="true")
    script(server, "Look", "Found it")
    call = ("subagent", {"agent": "scout", "task": "Look"})
    script(server, "Go", call, bash("sleep 0.5"), "Saw it")
    async with await with_agents() as session:
        await session.prompt("Go")
        assert results(session)[0].startswith("Started sub-agent #1")
        assert "Sub-agent #1 (scout) has finished" in told(session.messages)[0]


async def test_a_wrong_value_in_an_agent_file(server: FakeServer) -> None:
    agent_file(mine(), "scout", background="maybe")
    user = User()
    async with await with_agents(ui=user):
        (problem,) = [text for kind, text in user.seen if kind == "warning"]
    assert "scout.md: its background is not true or false" in problem
