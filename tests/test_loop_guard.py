"""The built-in extension `loop-guard`: what it counts, blocks, and stops.

The answers of the fake server hold one call each, so that every call is checked
after the one before it has ended, as it is when the model repeats a call turn by
turn.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, anthropic_reply, anthropic_tools
from test_builtin import put, settings
from test_cli import run
from test_interactive import opened
from test_sessions import read_all

from ppi import AgentSession, create_agent_session

NAME = "builtin:loop_guard"
CALL = ("bash", {"command": "echo -n hi; echo"})
RESULT = "hi\n"
BLOCKED = "loop guard blocked this call"
STOPPED = "Stopped by the loop guard"


def stops(server: FakeServer) -> None:
    """The same call, one per answer, until the guard stops the run."""
    for _ in range(STOPPING):
        tools(server, CALL)


STOPPING = 5
"""Calls enough for a stop: two run, two are blocked with the reason, one is stopped."""


def tools(server: FakeServer, *calls: tuple[str, dict[str, Any]]) -> None:
    server.reply(*anthropic_tools(*calls))


def says(server: FakeServer, *texts: str) -> None:
    server.reply(*anthropic_reply(*texts))


async def started(**options: Any) -> AgentSession:
    return await create_agent_session(extensions=[NAME], **options)


def recorded(path: Path | None) -> list[dict[str, Any]]:
    """What the guard has put in the file, in the order of it."""
    assert path
    return [
        entry["data"]
        for entry in read_all(path)
        if entry.get("customType") == "loop-guard"
    ]


def results(session: AgentSession) -> list[str]:
    """What the model was told about each call, in the order of it."""
    return [
        message["content"][0]["text"]
        for message in session.messages
        if message["role"] == "toolResult" and message["content"][0]["type"] == "text"
    ]


def said(session: AgentSession) -> str:
    """The text of the last answer of the model."""
    last = session.messages[-1]
    assert last["role"] == "assistant" and last["content"][0]["type"] == "text"
    return last["content"][0]["text"]


def answer(session: AgentSession) -> Any:
    return [m for m in session.messages if m["role"] == "assistant"][-1]


# Blocked, and then stopped


async def test_the_third_same_call_is_blocked_with_the_reason(
    server: FakeServer,
) -> None:
    tools(server, CALL)
    tools(server, CALL)
    tools(server, CALL)
    says(server, "Done")
    async with await started() as session:
        await session.prompt("Go")
        told = results(session)
        count = recorded(session.session_file)
    assert told[:2] == [RESULT, RESULT]
    assert len(told) == 3 and BLOCKED in told[2] and "third" in told[2]
    assert count == [{"blocked": 3, "tool": "bash", "input": CALL[1]}]
    assert "Done" in said(session)


async def test_the_run_stops_if_the_model_repeats_the_blocked_call(
    server: FakeServer,
) -> None:
    stops(server)
    says(server, "Done")
    async with await started() as session:
        await session.prompt("Go")
        told = results(session)
        path = session.session_file
        count = recorded(path)
    assert told[:2] == [RESULT, RESULT]
    # Told why twice, each time with the call it repeated, and then stopped.
    assert len(told) == 5 and BLOCKED in told[2] and BLOCKED in told[3]
    assert "third" in told[2] and "fourth" in told[3]
    assert STOPPED in told[4] and BLOCKED not in told[4]
    assert answer(session)["stopReason"] == "aborted"
    # The stop is in the file, so that a continued session does not go on by itself.
    assert [c["blocked"] for c in count[:-1]] == [3, 4, 5]
    assert count[-1] == {"stopped": True}


async def test_a_continued_session_starts_the_count_again(server: FakeServer) -> None:
    stops(server)
    async with await started() as session:
        await session.prompt("Go")
        path = session.session_file
    # The user speaks again, and the model repeats itself from the start.
    stops(server)
    says(server, "Done")
    async with await started(session_file=path) as again:
        before = len(results(again))
        await again.prompt("Go on")
        told = results(again)[before:]
        entries = recorded(path)
    # A prompt of the user starts the count again: two run, then the third is blocked
    # with its reason, twice, and then the run is stopped as before.
    assert told[:2] == [RESULT, RESULT]
    assert BLOCKED in told[2] and "third" in told[2]
    assert STOPPED in told[-1]
    assert answer(again)["stopReason"] == "aborted"
    # The file holds the first stop, then this one, each with what led to it.
    assert [e["blocked"] for e in entries if "blocked" in e] == [3, 4, 5, 3, 4, 5]
    assert entries.count({"stopped": True}) == 2


# What does not count


async def test_an_edit_between_the_calls_ends_the_count(server: FakeServer) -> None:
    edit = ("write", {"path": "made", "content": "x"})
    tools(server, CALL)
    tools(server, CALL)
    tools(server, edit)
    tools(server, CALL)
    tools(server, CALL)
    says(server, "Done")
    async with await started() as session:
        await session.prompt("Go")
    assert results(session) == [
        RESULT,
        RESULT,
        "Successfully wrote to made",
        RESULT,
        RESULT,
    ]
    assert "Done" in said(session)
    assert recorded(session.session_file) == []


@pytest.mark.parametrize(
    "edit",
    [
        # The tool runs and fails: there is no such file.
        ("edit", {"path": "absent", "edits": [{"oldText": "a", "newText": "b"}]}),
        # The call is not even valid, so the tool never runs.
        ("edit", {"path": "absent", "oldText": "a", "newText": "b"}),
    ],
    ids=["failed", "invalid"],
)
async def test_an_edit_that_fails_does_not_end_the_count(
    server: FakeServer, edit: tuple[str, dict[str, Any]]
) -> None:
    tools(server, CALL)
    tools(server, CALL)
    tools(server, edit)
    tools(server, CALL)
    says(server, "Done")
    async with await started() as session:
        await session.prompt("Go")
    told = results(session)
    assert told[:2] == [RESULT, RESULT] and "edit" in told[2].lower()
    # The call after the failed one is the third of the streak, not the first of a new one.
    assert len(told) == 4 and BLOCKED in told[3] and "third" in told[3]
    assert recorded(session.session_file)[0]["blocked"] == 3


async def test_the_same_call_with_a_new_result_is_not_blocked(
    server: FakeServer,
) -> None:
    poll = ("bash", {"command": "date +%N"})
    tools(server, poll)
    tools(server, poll)
    tools(server, poll)
    says(server, "Done")
    async with await started() as session:
        await session.prompt("Go")
    told = results(session)
    assert len(told) == 3 and len(set(told)) == 3
    assert recorded(session.session_file) == []


async def test_calls_that_take_turns_are_not_blocked(server: FakeServer) -> None:
    first = ("bash", {"command": "echo one"})
    second = ("bash", {"command": "echo two"})
    tools(server, first)
    tools(server, second)
    tools(server, first)
    tools(server, second)
    tools(server, first)
    says(server, "Done")
    async with await started() as session:
        await session.prompt("Go")
    assert recorded(session.session_file) == []


async def test_calls_of_one_answer_are_not_repetitions(server: FakeServer) -> None:
    # Siblings are checked before any of them has a result, so none repeats one.
    tools(server, CALL, CALL, CALL, CALL)
    says(server, "Done")
    async with await started() as session:
        await session.prompt("Go")
    assert results(session) == [RESULT] * 4
    assert recorded(session.session_file) == []
    assert "Done" in said(session)


async def test_a_prompt_of_the_user_starts_the_count_again(
    server: FakeServer,
) -> None:
    tools(server, CALL)
    tools(server, CALL)
    tools(server, CALL)
    says(server, "Ok")
    # A new prompt starts the count again: the first two run, where a count that went
    # on would have stopped the run at once.
    stops(server)
    says(server, "Done")
    async with await started() as session:
        await session.prompt("Go")
        first = results(session)
        await session.prompt("Go again")
        second = results(session)
    assert BLOCKED in first[-1]
    assert second[: len(first) + 2] == first + [RESULT, RESULT]
    assert STOPPED in second[len(first) + 4]
    assert answer(session)["stopReason"] == "aborted"


# The setting


async def test_loop_guard_limit(server: FakeServer) -> None:
    tools(server, CALL)
    tools(server, CALL)
    says(server, "Done")
    async with await started(settings={"loopGuardLimit": 2}) as session:
        await session.prompt("Go")
    told = results(session)
    assert BLOCKED in told[-1] and "second" in told[-1]


@pytest.mark.parametrize("value", [1, 0, -2, True, 1.5, "3", None])
async def test_a_loop_guard_limit_that_is_wrong(server: FakeServer, value: Any) -> None:
    errors: list[Any] = []
    session = await started(
        settings={"loopGuardLimit": value}, on_extension_error=errors.append
    )
    assert [error.extension for error in errors] == [NAME]
    assert "loopGuardLimit" in str(errors[0].__cause__)
    await session.close()


# Without the extension


async def test_without_the_extension_nothing_is_counted(server: FakeServer) -> None:
    tools(server, CALL)
    tools(server, CALL)
    tools(server, CALL)
    says(server, "Done")
    async with await create_agent_session() as session:
        await session.prompt("Go")
    assert len([m for m in session.messages if m["role"] == "toolResult"]) == 3
    assert session.session_file
    assert "loop-guard" not in session.session_file.read_text("utf-8")


# The real command


def test_the_real_ppi(server: FakeServer, tmp_path: Path) -> None:
    stops(server)
    put(settings(), {"extensions": [NAME]})
    result = run("-p", "Echo hi")
    # The run was stopped: the prompt ends as aborted, and `ppi` says so on stderr.
    assert result.returncode == 1
    assert result.stdout == ""
    assert "aborted" in result.stderr
    assert not Path("looped").exists()
    (path,) = Path.home().rglob("*.jsonl")
    lines = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    blocked = [e for e in lines if e.get("customType") == "loop-guard"]
    assert [e["data"]["blocked"] for e in blocked[:-1]] == [3, 4, 5]
    assert blocked[-1]["data"] == {"stopped": True}
    ends = [
        e["message"]
        for e in lines
        if e.get("type") == "message" and e["message"]["role"] == "toolResult"
    ]
    assert BLOCKED in ends[2]["content"][0]["text"]
    assert BLOCKED in ends[3]["content"][0]["text"]
    assert STOPPED in ends[4]["content"][0]["text"]
    assert all(end["isError"] for end in ends[2:5])
    answer = [e["message"] for e in lines if e.get("type") == "message"][-1]
    assert answer["stopReason"] == "aborted"


def test_the_real_ppi_can_be_continued(server: FakeServer, tmp_path: Path) -> None:
    stops(server)
    put(settings(), {"extensions": [NAME]})
    result = run("-p", "Echo hi")
    assert result.returncode == 1
    tools(server, CALL)
    says(server, "Done")
    second = run("--resume", "-p", "Go on", typed="1\n")
    assert second.returncode == 0, second.stderr
    assert second.stdout == "Done\n"


def test_the_screen_says_why(server: FakeServer, tmp_path: Path) -> None:
    stops(server)
    put(settings(), {"extensions": [NAME]})
    with opened() as window:
        window.send("Echo hi")
        shown = window.wait(STOPPED, seconds=30)
        assert STOPPED in shown
