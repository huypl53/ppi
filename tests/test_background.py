"""The built-in extension `background`."""

import asyncio
import signal
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply, anthropic_tools
from test_builtin import entries, put, settings
from test_cli import PPI, run
from test_extension_ui import User
from test_interactive import opened
from test_tools import LINGER, Alive

from ppi import (
    AgentSession,
    create_agent_session,
    load_settings,
)

ON = "builtin:background"


def start(server: FakeServer, *commands: str) -> None:
    """Let the model start these commands in the background, and then answer."""
    calls = [("job_start", {"command": command}) for command in commands]
    server.reply(*anthropic_tools(*calls))
    server.reply(*anthropic_reply("Started"))


def job_messages(session: AgentSession) -> list[str]:
    return [
        "".join(b["text"] for b in m["content"])
        for m in session.messages
        if m["role"] == "custom" and m.get("customType") == "background"
    ]


def outcomes(session: AgentSession) -> list[dict[str, Any]]:
    return [
        dict(message)
        for message in session.messages
        if message["role"] == "toolResult"
        and message.get("toolName") in ("job_start", "job_output", "job_stop")
    ]


def states(session_file: Path | None) -> list[dict[str, Any]]:
    assert session_file
    return [
        entry["data"]
        for entry in entries(session_file)
        if entry.get("customType") == "background"
        and isinstance(entry.get("data"), dict)
    ]


# What the model is told


async def test_it_starts_and_tells_the_end_when_idle(server: FakeServer) -> None:
    server.reply(*anthropic_tools(("job_start", {"command": "echo finished"})))
    server.reply(*anthropic_reply("Started"))
    server.reply(*anthropic_reply("Saw it"))
    async with await create_agent_session(extensions=[ON]) as session:
        await session.prompt("Go")
        await session.wait_for_idle()
        (first,) = outcomes(session)
        assert first["isError"] is False
        assert "#1" in first["content"][0]["text"]
    assert [data["state"] for data in states(session.session_file)] == [
        "started",
        "done",
    ]
    assert "#1" in server.requests[-1].body["messages"][-1]["content"][0]["text"]


async def test_the_message_comes_while_the_agent_works(server: FakeServer) -> None:
    barrier = Barrier()
    server.reply(*anthropic_tools(("job_start", {"command": "sleep 0.2; echo done"})))
    server.reply(*anthropic_tools(("bash", {"command": "echo still working"})))
    server.reply(*anthropic_reply(barrier, "Still working"))
    server.reply(*anthropic_reply("Saw it end"))
    async with await create_agent_session(extensions=[ON]) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        # The job ends while the model streams its answer, which the barrier holds.
        await asyncio.to_thread(barrier.reached.wait, 10)
        await asyncio.sleep(0.3)
        barrier.release()
        await prompt
    texts = job_messages(session)
    assert len(texts) == 1
    assert "exit code 0" in texts[0]
    assert "done" in texts[0]


async def test_a_failure_is_reported_with_its_status(server: FakeServer) -> None:
    server.reply(*anthropic_tools(("job_start", {"command": "exit 3"})))
    server.reply(*anthropic_reply("Started"))
    server.reply(*anthropic_reply("Saw the failure"))
    async with await create_agent_session(extensions=[ON]) as session:
        await session.prompt("Go")
        await session.wait_for_idle()
    (message,) = job_messages(session)
    assert "failed" in message
    assert "exit code 3" in message


async def test_job_output_shows_what_it_wrote_so_far(server: FakeServer) -> None:
    barrier = Barrier()
    server.reply(
        *anthropic_tools(
            ("job_start", {"command": "echo first; sleep 30"}),
            ("job_output", {}),
        )
    )
    server.reply(*anthropic_reply("Seen"))
    async with await create_agent_session(extensions=[ON]) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await asyncio.sleep(0.3)
        barrier.release()
        await prompt
    (start, shown) = outcomes(session)
    assert "still runs" in shown["content"][0]["text"]
    assert "first" in shown["content"][0]["text"]


async def test_job_stop_ends_it_with_all_it_started(
    server: FakeServer, tmp_path: Path
) -> None:
    alive = Alive(tmp_path / "project")
    server.reply(*anthropic_tools(("job_start", {"command": LINGER + "echo up"})))
    server.reply(*anthropic_tools(("job_stop", {"argument": "1"})))
    server.reply(*anthropic_reply("Stopped"))
    try:
        async with await create_agent_session(extensions=[ON]) as session:
            prompt = asyncio.create_task(session.prompt("Go"))
            await asyncio.to_thread(alive.wait_until_up)
            await prompt
            (stopped,) = outcomes(session)[1:]
            assert "was stopped" in stopped["content"][0]["text"]
            assert "exit code" in stopped["content"][0]["text"]
            await asyncio.to_thread(alive.wait_until_gone)
    finally:
        alive.kill()


async def test_a_job_that_is_already_over_says_so(server: FakeServer) -> None:
    server.reply(*anthropic_tools(("job_start", {"command": "echo quick"})))
    server.reply(*anthropic_tools(("job_stop", {"argument": "1"})))
    server.reply(*anthropic_reply("Too late"))
    async with await create_agent_session(extensions=[ON]) as session:
        await session.prompt("Go")
    (stopped,) = outcomes(session)[1:]
    assert "was already over" in stopped["content"][0]["text"]


# The limit and the setting


async def test_one_too_many_is_refused_with_the_reason(server: FakeServer) -> None:
    barrier = Barrier()
    calls = [("job_start", {"command": f"sleep 30; #{number}"}) for number in range(4)]
    server.reply(*anthropic_tools(*calls))
    server.reply(*anthropic_tools(("job_start", {"command": "sleep 30; : fifth"})))
    server.reply(*anthropic_reply("Refused", barrier))
    async with await create_agent_session(extensions=[ON]) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await asyncio.sleep(0.3)
        barrier.release()
        await prompt
    results = outcomes(session)
    assert len(results) == 5
    assert all(result["isError"] is False for result in results[:4])
    (too_many,) = results[4:]
    assert too_many["isError"] is True
    assert "already 4 background jobs" in too_many["content"][0]["text"]


async def test_background_jobs_in_the_settings_changes_the_limit(
    server: FakeServer,
) -> None:
    put(settings(), {"extensions": [ON], "backgroundJobs": 1})
    barrier = Barrier()
    server.reply(*anthropic_tools(("job_start", {"command": "sleep 30; : one"})))
    server.reply(*anthropic_tools(("job_start", {"command": "sleep 30; : two"})))
    server.reply(*anthropic_reply("Refused", barrier))
    async with await create_agent_session(
        extensions=[ON], settings=load_settings()
    ) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await asyncio.sleep(0.3)
        barrier.release()
        await prompt
    results = outcomes(session)
    assert results[0]["isError"] is False
    assert results[1]["isError"] is True
    assert "already 1 background jobs" in results[1]["content"][0]["text"]


@pytest.mark.parametrize("value", ['"2"', 0, True, None])
def test_a_setting_of_the_wrong_form_is_refused(
    server: FakeServer, value: object
) -> None:
    put(settings(), {"extensions": [ON], "backgroundJobs": value})
    server.reply(*anthropic_reply("Hi"))
    result = run("-p", "Go", "-e", ON)
    assert result.returncode == 1
    assert '"backgroundJobs" in the settings must be a number of at least 1' in (
        result.stderr
    )
    assert server.requests == []


def test_without_the_extension_the_request_is_the_same(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))
    without = run("-p", "Hi")
    server.reply(*anthropic_reply("Hello"))
    with_the_tool = run("-p", "Hi", "-e", ON)
    assert (without.returncode, with_the_tool.returncode) == (0, 0)
    bodies = [request.body for request in server.requests]
    without_tools = [tool["name"] for tool in bodies[0]["tools"]]
    with_tools = [tool["name"] for tool in bodies[1]["tools"]]
    assert without_tools == ["read", "bash", "edit", "write"]
    assert with_tools[:4] == without_tools
    assert with_tools[4:] == ["job_start", "job_output", "job_stop"]


# Long output


async def test_a_long_output_is_cut_and_saved_in_a_file(server: FakeServer) -> None:
    server.reply(
        *anthropic_tools(("job_start", {"command": "yes long | head -c 90000"}))
    )
    server.reply(*anthropic_reply("Started"))
    server.reply(*anthropic_reply("Saw the end"))
    async with await create_agent_session(extensions=[ON]) as session:
        await session.prompt("Go")
        await session.wait_for_idle()
        await asyncio.sleep(0.3)
    (message,) = job_messages(session)
    path = message.rpartition("[Full output: ")[2].partition("]")[0]
    assert path
    assert await asyncio.to_thread(lambda: Path(path).stat().st_size) == 90000
    shown = message.rpartition("\n\n[Full output")[0]
    assert len(shown) < 60000


# What the user sees


async def test_jobs_and_the_status_line(server: FakeServer) -> None:
    user = User()
    barrier = Barrier()
    server.reply(*anthropic_tools(("job_start", {"command": "echo gone; sleep 0.4"})))
    server.reply(*anthropic_reply(barrier, "Working"))
    async with await create_agent_session(extensions=[ON], ui=user) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await asyncio.sleep(0.05)
        await session.prompt("/jobs")
        shown = user.seen[-1][1]
        assert "#1" in shown
        assert "running" in shown
        assert ("background", "1 background job running") in user.seen
        barrier.release()
        await prompt
        # The end of the job follows the end of the run, and the status line follows it.
        await session.wait_for_idle()
        await asyncio.sleep(0.6)
        await session.prompt("/jobs")
        shown = user.seen[-1][1]
        assert "done" in shown
        assert ("background", None) in user.seen


# In the terminal


def test_the_terminal_shows_the_jobs_and_the_number(server: FakeServer) -> None:
    barrier = Barrier()
    server.reply(*anthropic_tools(("job_start", {"command": "echo began; sleep 0.5"})))
    server.reply(*anthropic_reply(barrier, "Working"))
    server.reply(*anthropic_reply("Done"))
    with opened("-e", ON) as window:
        window.send("Go")
        window.wait("1 background job running")
        window.type("\x03")
        window.wait_until_idle()
        window.send("/jobs")
        shown = window.wait("running")
        assert "#1" in shown
        barrier.release()
        window.wait("Done")
        window.wait(lambda text: "1 background job" not in text)


# The end of the session and of the process


async def test_the_end_of_the_session_stops_the_jobs(
    server: FakeServer, tmp_path: Path
) -> None:
    alive = Alive(tmp_path / "project")
    server.reply(*anthropic_tools(("job_start", {"command": LINGER + "echo up"})))
    server.reply(*anthropic_reply("Started"))
    try:
        async with await create_agent_session(extensions=[ON]) as session:
            prompt = asyncio.create_task(session.prompt("Go"))
            await asyncio.to_thread(alive.wait_until_up)
            await prompt
        await asyncio.to_thread(alive.wait_until_gone)
        assert [data["state"] for data in states(session.session_file)][-1] == "stopped"
    finally:
        alive.kill()


def test_the_end_of_the_process_stops_the_jobs(
    server: FakeServer, tmp_path: Path
) -> None:
    alive = Alive(tmp_path / "project")
    server.reply(*anthropic_tools(("job_start", {"command": LINGER + "echo up"})))
    server.reply(*anthropic_reply("Started"))
    try:
        with subprocess.Popen(
            [PPI, "-e", ON, "-p", "Go"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ) as process:
            alive.wait_until_up()
            process.send_signal(signal.SIGTERM)
            assert process.wait(20) in (0, 128 + signal.SIGTERM)
        alive.wait_until_gone()
    finally:
        alive.kill()


def test_ctrl_d_ends_the_conversation_and_the_jobs(
    server: FakeServer, tmp_path: Path
) -> None:
    alive = Alive(tmp_path / "project")
    server.reply(*anthropic_tools(("job_start", {"command": LINGER + "echo up"})))
    server.reply(*anthropic_reply("Started"))
    try:
        with opened("-e", ON) as window:
            window.send("Go")
            alive.wait_until_up()
            window.type("\x04")
            assert window.leave() == 0
            alive.wait_until_gone()
    finally:
        alive.kill()


# Gates


async def test_a_gate_sees_the_command_and_can_block_it(server: FakeServer) -> None:
    put(
        "gate.py",
        """
def extension(pi):
    @pi.on("tool_call")
    async def gate(event, ctx):
        if "rm -rf" in event["input"].get("command", ""):
            return {"block": True, "reason": "never"}
""",
    )
    server.reply(*anthropic_tools(("job_start", {"command": "echo hi; rm -rf x"})))
    server.reply(*anthropic_reply("It was blocked"))
    async with await create_agent_session(extensions=["gate.py", ON]) as session:
        await session.prompt("Go")
        (refused,) = outcomes(session)
    assert refused["isError"] is True
    assert "never" in refused["content"][0]["text"]
    assert not states(session.session_file)
