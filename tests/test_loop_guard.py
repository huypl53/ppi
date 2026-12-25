"""The built-in extension `loop-guard`: what it counts, blocks, and stops.

The answers of the fake server hold one call each, so that every call is checked
after the one before it has ended, as it is when the model repeats a call turn by
turn, unless a test says otherwise.
"""

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, anthropic_reply, anthropic_tools
from test_builtin import entries, put, results, settings
from test_cli import run
from test_interactive import opened

from ppi import AgentSession, ExtensionAPI, create_agent_session

NAME = "builtin:loop_guard"
CALL = ("bash", {"command": "echo -n hi; echo"})
RESULT = "hi\n"
BLOCKED = "loop guard blocked this call"
STOPPED = "Stopped by the loop guard"
STOPPING = 5
"""Calls enough for a stop: two run, two are blocked with the reason, one stops the run."""


def tools(server: FakeServer, *calls: tuple[str, dict[str, Any]]) -> None:
    server.reply(*anthropic_tools(*calls))


def says(server: FakeServer, *texts: str) -> None:
    server.reply(*anthropic_reply(*texts))


def stops(server: FakeServer) -> None:
    """The same call, one per answer, until the guard stops the run."""
    for _ in range(STOPPING):
        tools(server, CALL)


async def started(**options: Any) -> AgentSession:
    return await create_agent_session(extensions=[NAME], **options)


def blocked(session: AgentSession) -> list[dict[str, Any]]:
    """What the audit says about the calls the guard blocked, in order."""
    assert session.session_file
    return [
        entry["data"]
        for entry in entries(session.session_file)
        if entry.get("customType") == "ppi.audit"
        and entry["data"].get("kind") == "tool_blocked"
        and entry["data"].get("extension") == NAME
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
        audit = blocked(session)
    assert told[:2] == [RESULT, RESULT]
    assert len(told) == 3 and BLOCKED in told[2] and "third" in told[2]
    assert len(audit) == 1 and audit[0]["toolName"] == "bash"
    assert "Done" in said(session)


async def test_the_run_stops_if_the_model_repeats_the_blocked_call_twice(
    server: FakeServer,
) -> None:
    stops(server)
    says(server, "Done")
    async with await started() as session:
        await session.prompt("Go")
        told = results(session)
    assert told[:2] == [RESULT, RESULT]
    # Told why twice, each time with how often, and then stopped.
    assert len(told) == 5
    assert BLOCKED in told[2] and "third" in told[2]
    assert BLOCKED in told[3] and "fourth" in told[3]
    assert BLOCKED in told[4] and "fifth" in told[4]
    assert answer(session)["stopReason"] == "aborted"
    assert len(blocked(session)) == 3


async def test_a_new_prompt_of_the_user_starts_the_count_again(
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
    assert BLOCKED in first[-1] and "third" in first[-1]
    assert second[: len(first) + 2] == first + [RESULT, RESULT]
    assert "third" in second[len(first) + 2]
    assert answer(session)["stopReason"] == "aborted"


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
    assert told[:2] == [RESULT, RESULT]
    assert BLOCKED in told[2] and "third" in told[2]
    assert answer(again)["stopReason"] == "aborted"


async def test_a_message_of_an_extension_after_a_stop_does_not_block_for_good(
    server: FakeServer,
) -> None:
    """A run that an extension starts in a continued session is counted like any other."""

    def extension(pi: Any) -> None:
        def again() -> None:
            pi.send_message(
                {"customType": "again", "content": "Go on", "display": True},
                trigger_turn=True,
            )

        @pi.on("session_start")
        def _(_: Any, __: Any) -> None:
            # Later, when the session is open: from `session_start` itself, a message
            # only waits for the next prompt, as in pi.
            asyncio.get_running_loop().call_later(0.05, again)

    stops(server)
    async with await started() as session:
        await session.prompt("Go")
        path = session.session_file
    assert answer(session)["stopReason"] == "aborted"
    # The stopped session is continued, and an extension, not the user, starts the run:
    # the model makes the call, and it runs as after any prompt.
    tools(server, CALL)
    says(server, "Fine")
    async with await create_agent_session(
        extensions=[NAME, extension], session_file=path
    ) as again:
        for _ in range(100):
            if len(server.requests) > STOPPING + 2:
                break
            await asyncio.sleep(0.05)
        told = results(again)[2 * STOPPING - 5 :]
    assert told == [RESULT]
    assert said(again) == "Fine"
    assert answer(again)["stopReason"] == "stop"


async def test_a_loop_after_an_extension_woke_the_model_is_stopped_too(
    server: FakeServer,
) -> None:
    """Such as the end of a background job, after which its output is another one."""
    waker: list[ExtensionAPI] = []
    for _ in range(4 * STOPPING):
        tools(server, CALL)
    async with await create_agent_session(extensions=[waker.append, NAME]) as session:
        await session.prompt("Go")
        assert len(server.requests) == STOPPING
        waker[0].send_message(
            {"customType": "news", "content": "The job ended", "display": False},
            trigger_turn=True,
        )
        await session.wait_for_idle()
        assert len(server.requests) == 2 * STOPPING
        ran = [text for text in results(session) if text == RESULT]
        assert len(ran) == 4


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
    assert blocked(session) == []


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


async def test_another_call_ends_the_count_of_a_blocked_one(server: FakeServer) -> None:
    """Each loop is told why once; a stop needs the same call back in two more answers."""
    a = ("bash", {"command": "echo -n a; echo a >> a"})
    b = ("bash", {"command": "echo -n b; echo b >> b"})
    c = ("bash", {"command": "echo -n c; echo c >> c"})
    for call in (a, b, c):
        tools(server, call)
        tools(server, call)
        tools(server, call)
    says(server, "Done")
    async with await started() as session:
        await session.prompt("Go")
    told = results(session)
    assert told == ["a", "a", told[2], "b", "b", told[5], "c", "c", told[8]]
    assert all(
        BLOCKED in text and "third" in text for text in (told[2], told[5], told[8])
    )
    assert answer(session)["stopReason"] == "stop"
    assert said(session) == "Done"


async def test_work_between_blocked_calls_starts_their_count_again(
    server: FakeServer,
) -> None:
    call = ("bash", {"command": "echo x >> made; echo -n same"})
    writes = (
        ("write", {"path": "w", "content": "1"}),
        ("write", {"path": "w", "content": "2"}),
    )
    for write in writes:
        tools(server, call)
        tools(server, call)
        tools(server, call)
        tools(server, write)
    tools(server, call)
    tools(server, call)
    tools(server, call)
    says(server, "Done")
    async with await started() as session:
        await session.prompt("Go")
    told = results(session)
    assert told.count("same") == 6
    assert [BLOCKED in text for text in told].count(True) == 3
    assert answer(session)["stopReason"] == "stop"
    assert said(session) == "Done"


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
    assert blocked(session) == []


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
    assert blocked(session) == []


async def test_calls_of_one_answer_are_not_repetitions(server: FakeServer) -> None:
    # Siblings are checked before any of them has a result, so none repeats one.
    tools(server, CALL, CALL, CALL, CALL)
    says(server, "Done")
    async with await started() as session:
        await session.prompt("Go")
    assert results(session) == [RESULT] * 4
    assert blocked(session) == []
    assert "Done" in said(session)


async def test_blocked_calls_of_one_answer_are_one_time(server: FakeServer) -> None:
    """Three of a kind in one answer are all blocked, and the run goes on."""
    tools(server, CALL)
    tools(server, CALL)
    tools(server, CALL, CALL, CALL)
    says(server, "Done")
    async with await started() as session:
        await session.prompt("Go")
    told = results(session)
    assert told[:2] == [RESULT, RESULT]
    assert len(told) == 5 and all(BLOCKED in text for text in told[2:])
    assert answer(session)["stopReason"] == "stop"
    assert said(session) == "Done"


async def test_the_stop_comes_two_answers_after_a_blocked_one(
    server: FakeServer,
) -> None:
    tools(server, CALL)
    tools(server, CALL)
    tools(server, CALL, CALL, CALL)
    tools(server, CALL)
    tools(server, CALL)
    says(server, "Done")
    async with await started() as session:
        await session.prompt("Go")
    told = results(session)
    assert len(told) == 7 and all(BLOCKED in text for text in told[2:])
    # The parallel answer was the third time, in one; then the fourth, then the fifth.
    assert "third" in told[2] and "third" in told[3] and "third" in told[4]
    assert "fourth" in told[5] and "fifth" in told[6]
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
    assert "loop guard" not in session.session_file.read_text("utf-8")


# The real command


def test_the_real_ppi_tells_why_it_stopped(server: FakeServer, tmp_path: Path) -> None:
    stops(server)
    put(settings(), {"extensions": [NAME]})
    result = run("-p", "Echo hi")
    # The run was stopped, and `ppi` says on stderr what stopped it.
    assert result.returncode == 1
    assert result.stdout == ""
    assert STOPPED in result.stderr and 'the tool "bash"' in result.stderr
    assert result.stderr.count(STOPPED) == 1
    (path,) = Path.home().rglob("*.jsonl")
    lines = entries(path)
    audit = [
        e["data"]
        for e in lines
        if e.get("customType") == "ppi.audit"
        and e["data"].get("kind") == "tool_blocked"
    ]
    assert len(audit) == 3 and all(e["extension"] == NAME for e in audit)
    ends = [
        e["message"]
        for e in lines
        if e.get("type") == "message" and e["message"]["role"] == "toolResult"
    ]
    assert [BLOCKED in e["content"][0]["text"] for e in ends[2:5]] == [True] * 3
    assert all(e["isError"] for e in ends[2:5])
    answer = [e["message"] for e in lines if e.get("type") == "message"][-1]
    assert answer["stopReason"] == "aborted"
    # Nothing of the guard's own is in the session: the audit is the record.
    assert not any(e.get("customType") == "loop-guard" for e in lines)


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


def test_the_screen_says_why_once(server: FakeServer, tmp_path: Path) -> None:
    stops(server)
    put(settings(), {"extensions": [NAME]})
    with opened() as window:
        window.send("Echo hi")
        shown = window.wait(STOPPED, seconds=30)
        text = window.wait_until_idle()
    assert text.count(STOPPED) == 1, text
    assert shown.count(STOPPED) == 1
    assert "Interrupted." in text


def test_the_screen_goes_on_after_each_loop_is_blocked_once(
    server: FakeServer, tmp_path: Path
) -> None:
    put(settings(), {"extensions": [NAME]})
    a = ("bash", {"command": "echo -n a"})
    b = ("bash", {"command": "echo -n b"})
    for call in (a, b):
        tools(server, call)
        tools(server, call)
        tools(server, call)
    says(server, "All done")
    with opened() as window:
        window.send("Go")
        text = window.wait("All done")
        text = window.wait_until_idle()
    assert text.count(BLOCKED) == 2, text
    assert STOPPED not in text and "Interrupted." not in text
