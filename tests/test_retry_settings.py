"""The settings under `retry`: how often a failed request is sent again, and how long is
waited.

As in pi 1.11.0: `enabled`, `maxRetries`, `baseDelayMs` and `maxAgentDelayMs`, with its
defaults. Without them everything is as before.
"""

import json
import re
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, anthropic_reply
from test_cli import run
from test_compaction import history
from test_compaction import opened as opened_session
from test_interactive import opened
from test_retry import outline, refusal
from test_sessions import read

from ppi import (
    AgentEvent,
    AutoRetryEnd,
    CompactionError,
    SettingsError,
    create_agent_session,
)

BUSY = 529


def settings(retry: object = None, **more: Any) -> dict[str, Any]:
    """The settings of a user, as `ppi` reads them."""
    result: dict[str, Any] = dict(more)
    if retry is not None:
        result["retry"] = retry
    return result


def write(retry: object, *, project: bool = False) -> Path:
    """Write the settings of the user, or of a project, with `retry` in them."""
    folder = Path(".ppi") if project else Path.home() / ".ppi"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "settings.json"
    path.write_text(json.dumps(settings(retry)), encoding="utf-8")
    return path


def refuse(server: FakeServer, times: int, status: int = BUSY) -> None:
    """The server refuses the next `times` requests."""
    for number in range(times):
        server.reply(refusal(f"Busy {number}"), status=status)


def waits(events: list[AgentEvent]) -> list[tuple[int, int, int]]:
    """Each retry a subscriber was told about: the attempt, of how many, and after how
    many milliseconds."""
    return [
        (event["attempt"], event["maxAttempts"], event["delayMs"])
        for event in events
        if event["type"] == "auto_retry_start"
    ]


def end(events: list[AgentEvent]) -> list[AutoRetryEnd]:
    """How the retries ended, as a subscriber was told."""
    return [event for event in events if event["type"] == "auto_retry_end"]


def outline_of(path: Path) -> list[str]:
    """What follows the first message, without the audit notes."""
    return outline(
        [
            entry
            for entry in read(path)[5:]
            if not (
                entry["type"] == "custom" and entry.get("customType") == "ppi.audit"
            )
        ]
    )


async def test_max_retries_decides_how_many_failed_answers_are_sent_again(
    server: FakeServer,
) -> None:
    """Five failures, then an answer: with five retries the answer still comes."""
    refuse(server, 5)
    server.reply(*anthropic_reply("The answer"))
    events: list[AgentEvent] = []
    async with await create_agent_session(
        settings=settings({"maxRetries": 5})
    ) as session:
        session.subscribe(events.append)
        await session.prompt("Hi")
        assert session.last_assistant_text == "The answer"
        path = session.session_file
        assert path
    assert len(server.requests) == 6
    # The session has five failed answers, each taken out of the context, then the answer.
    assert outline_of(path) == [*["error", "context_edit"] * 5, "stop"]
    assert waits(events) == [
        # The waits of the test's short default: doubled for each attempt, in ms.
        *[(attempt, 5, 2 ** (attempt - 1)) for attempt in range(1, 6)],
    ]
    assert end(events) == [{"type": "auto_retry_end", "success": True, "attempt": 5}]


@pytest.mark.parametrize(
    "retry", [{"maxRetries": 1}, {"maxRetries": 1, "enabled": True}]
)
async def test_one_retry_lets_the_second_failure_end_the_run(
    server: FakeServer, retry: dict[str, object]
) -> None:
    refuse(server, 5)
    server.reply(*anthropic_reply("Too late"))
    events: list[AgentEvent] = []
    async with await create_agent_session(settings=settings(retry)) as session:
        session.subscribe(events.append)
        await session.prompt("Hi")
        path = session.session_file
        assert path
    assert len(server.requests) == 2
    assert outline_of(path) == ["error", "context_edit", "error"]
    errors = [
        entry["message"]["errorMessage"][-6:]
        for entry in read(path)
        if entry["type"] == "message" and entry["message"].get("stopReason") == "error"
    ]
    assert errors == ["Busy 0", "Busy 1"]
    assert waits(events) == [(1, 1, 1)]
    # The end tells of the failure that ended the retries.
    last = read(path)[-1]["message"]
    assert end(events) == [
        {
            "type": "auto_retry_end",
            "success": False,
            "attempt": 1,
            "finalError": last["errorMessage"],
        }
    ]
    assert events[-1] == {
        "type": "agent_settled",
        "aborted": False,
        "isOutage": True,
    }


async def test_retries_can_be_turned_off(server: FakeServer) -> None:
    refuse(server, 5)
    server.reply(*anthropic_reply("Too late"))
    events: list[AgentEvent] = []
    async with await create_agent_session(
        settings=settings({"enabled": False})
    ) as session:
        session.subscribe(events.append)
        await session.prompt("Hi")
        path = session.session_file
        assert path
    assert len(server.requests) == 1
    assert outline_of(path) == ["error"]
    assert not [event for event in events if event["type"].startswith("auto_retry")]


@pytest.mark.parametrize(
    "retry",
    [
        {"maxRetries": 5},
        {"maxRetries": 5, "baseDelayMs": 1},
        {"enabled": True, "maxRetries": 9},
    ],
)
async def test_a_refused_key_is_never_sent_again(
    server: FakeServer, retry: dict[str, object]
) -> None:
    """Whatever is set: as before, a 401 is explained and not retried."""
    server.reply(refusal("Bad key"), status=401)
    server.reply(*anthropic_reply("Too late"))
    events: list[AgentEvent] = []
    async with await create_agent_session(settings=settings(retry)) as session:
        session.subscribe(events.append)
        await session.prompt("Hi")
        path = session.session_file
        assert path
    assert len(server.requests) == 1
    assert outline_of(path) == ["error"]
    assert not [event for event in events if event["type"].startswith("auto_retry")]


@pytest.mark.parametrize(
    ("retry", "expected"),
    [
        # Doubled, but a wait that would pass the cap is cut to it.
        ({"baseDelayMs": 20, "maxAgentDelayMs": 50}, [20, 40, 50]),
        (
            {"baseDelayMs": 20, "maxRetries": 5, "maxAgentDelayMs": 50},
            [20, 40, 50, 50, 50],
        ),
        # A cap below the first wait leaves nothing of the doubling.
        ({"baseDelayMs": 20, "maxAgentDelayMs": 30}, [20, 30, 30]),
        # A cap of zero waits nothing, but still sends the request again.
        ({"baseDelayMs": 20, "maxAgentDelayMs": 0}, [0, 0, 0]),
    ],
)
async def test_no_wait_is_longer_than_max_agent_delay(
    server: FakeServer, retry: dict[str, object], expected: list[int]
) -> None:
    refuse(server, 20)
    server.reply(*anthropic_reply("Fine"))
    events: list[AgentEvent] = []
    async with await create_agent_session(settings=settings(retry)) as session:
        session.subscribe(events.append)
        await session.prompt("Hi")
    delays = [e["delayMs"] for e in events if e["type"] == "auto_retry_start"]
    assert delays == expected
    assert len(server.requests) == len(expected) + 1


@pytest.mark.parametrize(
    ("retry", "named"),
    [
        ({"maxRetries": -1}, "retry.maxRetries"),
        ({"maxRetries": "three"}, "retry.maxRetries"),
        ({"maxRetries": True}, "retry.maxRetries"),
        ({"baseDelayMs": -5}, "retry.baseDelayMs"),
        ({"baseDelayMs": "soon"}, "retry.baseDelayMs"),
        ({"maxAgentDelayMs": -1}, "retry.maxAgentDelayMs"),
        ({"enabled": "yes"}, "retry.enabled"),
        ("three", "retry"),
        ([1, 2], "retry"),
    ],
)
async def test_wrong_value_is_an_error_at_the_start_that_names_the_setting(
    server: FakeServer, retry: object, named: str
) -> None:
    with pytest.raises(SettingsError, match=named):
        await create_agent_session(settings=settings(retry))
    # Nothing was sent to the provider.
    assert server.requests == []


def test_command_refuses_a_wrong_value_at_the_start(server: FakeServer) -> None:
    write({"maxRetries": -1})
    server.reply(*anthropic_reply("Too late"))
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert "retry.maxRetries must be a number, zero or more." in result.stderr
    assert "Traceback" not in result.stderr
    assert server.requests == []


@pytest.mark.parametrize(
    "retry",
    [
        {},
        {"maxRetries": 0},
        {"baseDelayMs": 0},
        {"maxRetries": 2.0, "baseDelayMs": 1500.5},
        # As in pi, where `attempt > maxRetries` ends them: a fraction rounds down.
        {"maxRetries": 2.5, "baseDelayMs": 20.7},
        # As in pi, `retry.provider` exists there. It is not read, and not an error.
        {"provider": {"maxRetries": 2, "maxRetryDelayMs": 10}},
    ],
)
async def test_values_that_pi_accepts_are_no_error(
    server: FakeServer, retry: object
) -> None:
    server.reply(*anthropic_reply("Fine"))
    async with await create_agent_session(settings=settings(retry)) as session:
        await session.prompt("Hi")
        assert session.last_assistant_text == "Fine"


async def test_a_fraction_rounds_down_as_in_pi(server: FakeServer) -> None:
    """Pi ends the retries once `attempt > maxRetries`, so 2.5 allows two."""
    refuse(server, 5)
    server.reply(*anthropic_reply("Too late"))
    events: list[AgentEvent] = []
    async with await create_agent_session(
        settings=settings({"maxRetries": 2.5, "baseDelayMs": 20.7})
    ) as session:
        session.subscribe(events.append)
        await session.prompt("Hi")
    assert len(server.requests) == 3
    assert waits(events) == [(1, 2, 20), (2, 2, 40)]


async def test_zero_retries_sends_the_request_once(server: FakeServer) -> None:
    refuse(server, 5)
    server.reply(*anthropic_reply("Too late"))
    events: list[AgentEvent] = []
    async with await create_agent_session(
        settings=settings({"maxRetries": 0})
    ) as session:
        session.subscribe(events.append)
        await session.prompt("Hi")
        path = session.session_file
        assert path
    assert len(server.requests) == 1
    assert outline_of(path) == ["error"]
    assert not [event for event in events if event["type"].startswith("auto_retry")]


def test_settings_of_a_trusted_project_win_over_those_of_the_user(
    server: FakeServer,
) -> None:
    write({"maxRetries": 1, "baseDelayMs": 1})
    write({"maxRetries": 3}, project=True)
    for approval, expected in ((["--approve"], 3), ([], 1)):
        # Just as many failures as the run sends requests, so none is left over.
        refuse(server, expected + 1)
        result = run(*approval, "-p", "Hi")
        assert (result.returncode, result.stdout) == (1, ""), result.stderr
        # The last failure ends the run: there is nothing after the last retry.
        shown = re.findall(r"Retrying in [\d.]+ s \(\d+ of (\d+)\)", result.stderr)
        assert shown == [str(expected)] * expected, result.stderr
        assert result.stderr.strip().endswith(f"Busy {expected}"), result.stderr
        assert ("not trusted" in result.stderr) is (not approval)
        server.requests.clear()


async def test_reload_applies_a_change_and_refuses_a_wrong_value(
    server: FakeServer,
) -> None:
    write({"maxRetries": 1, "baseDelayMs": 1})
    async with await create_agent_session(discover=True) as session:
        # Exactly two failures: with one retry, the second ends the run.
        refuse(server, 2)
        events: list[AgentEvent] = []
        session.subscribe(events.append)
        await session.prompt("Hi")
        assert len(server.requests) == 2
        assert waits(events) == [(1, 1, 1)]
        # The last failure ended the retries without success.
        assert [(e["attempt"], e["success"]) for e in end(events)] == [(1, False)]

        # A wrong value is refused. As the docstring of reload says, the session then
        # has no extensions and refuses prompts until a reload succeeds.
        write({"maxRetries": -1})
        with pytest.raises(SettingsError, match=r"retry\.maxRetries"):
            await session.reload()
        assert len(server.requests) == 2

        write({"maxRetries": 3, "baseDelayMs": 2})
        await session.reload()
        # Exactly four failures: the fourth request is answered.
        refuse(server, 3)
        server.reply(*anthropic_reply("Now it works"))
        events.clear()
        await session.prompt("Once more")
        assert session.last_assistant_text == "Now it works"
        assert len(server.requests) == 6
    assert waits(events) == [
        *[(attempt, 3, 2 * 2 ** (attempt - 1)) for attempt in (1, 2, 3)],
    ]
    assert end(events) == [{"type": "auto_retry_end", "success": True, "attempt": 3}]


@pytest.mark.parametrize(
    ("retry", "failures", "code", "status", "requests"),
    [
        # 1. Five failures, then an answer: with five retries it is printed.
        ({"maxRetries": 5, "baseDelayMs": 1}, 5, BUSY, 0, 6),
        # 2. With one retry, the second 529 ends the run.
        ({"maxRetries": 1, "baseDelayMs": 1}, 2, BUSY, 1, 2),
        # Counter-cases: as before, four end the run; off, so does the first.
        (None, 4, BUSY, 1, 4),
        ({"enabled": False}, 1, BUSY, 1, 1),
        # A 401 is never sent again, whatever is set.
        ({"maxRetries": 5}, 1, 401, 1, 1),
    ],
)
def test_print_mode_with_the_settings(
    server: FakeServer,
    retry: dict[str, object] | None,
    failures: int,
    code: int,
    status: int,
    requests: int,
) -> None:
    if retry is not None:
        write(retry)
    refuse(server, failures, status=code)
    server.reply(*anthropic_reply("The answer"))
    result = run("-p", "Hi")
    assert result.returncode == status, result.stderr
    assert result.stdout == ("The answer\n" if status == 0 else "")
    assert len(server.requests) == requests
    (path,) = (Path.home() / ".ppi" / "sessions").glob("*/*.jsonl")
    found = outline_of(path)
    errors = found.count("error")
    assert errors == failures
    assert found[-1] == ("stop" if status == 0 else "error")
    assert result.stderr.count("Retrying in") == requests - 1
    if requests > 1:
        # The screen has the real number of attempts.
        of = re.findall(r"Retrying in [\d.]+ s \(\d+ of (\d+)\)", result.stderr)
        assert len(set(of)) == 1, result.stderr


def test_the_screen_shows_the_new_number_of_attempts_after_a_reload(
    server: FakeServer,
) -> None:
    """In the conversation: `/reload` picks up a change to the settings."""
    write({"maxRetries": 1, "baseDelayMs": 1})
    with opened() as window:
        # Exactly two failures: with one retry, the second ends the run.
        refuse(server, 2)
        window.send("Hi")
        shown = window.wait("Retrying in 0.001 s (1 of 1)")
        assert "Busy 1" in window.wait_until_idle()
        assert len(server.requests) == 2

        write({"maxRetries": 3, "baseDelayMs": 1})
        window.send("/reload")
        window.wait("Loaded the settings again")
        window.wait_until_idle()
        # Three retries now, so the third failure is followed by a fourth request.
        refuse(server, 3)
        server.reply(*anthropic_reply("Reloaded and answered"))
        window.send("Again")
        for number in (1, 2, 3):
            window.wait(f"({number} of 3)")
        window.wait("Reloaded and answered")
        shown = window.wait_until_idle()
        assert len(server.requests) == 6
        assert "(1 of 1)" in shown
        assert shown.count("of 3)") == 3
        window.send("/quit")
        assert window.leave() == 0
    (path,) = (Path.home() / ".ppi" / "sessions").glob("*/*.jsonl")
    found = outline_of(path)
    assert found.count("error") == 5
    assert found[-1] == "stop"


@pytest.mark.parametrize(
    ("retry", "requests", "summary"),
    [
        # As any request, the one for a summary is sent again as the settings say.
        ({"maxRetries": 1, "baseDelayMs": 1}, 2, None),
        ({"maxRetries": 3, "baseDelayMs": 1}, 3, "Summary"),
        # Off, or none allowed: the first failure ends it.
        ({"enabled": False}, 1, None),
        ({"maxRetries": 0}, 1, None),
    ],
)
async def test_the_request_for_a_summary_follows_the_settings(
    server: FakeServer,
    tmp_path: Path,
    retry: dict[str, object],
    requests: int,
    summary: str | None,
) -> None:
    # Every request fails but the last, which is only answered when a summary is due.
    refuse(server, requests - 1 if summary else requests)
    if summary:
        server.reply(*anthropic_reply(summary))
    # An application passes the settings itself; the session discovers nothing.
    async with await opened_session(
        history(tmp_path), settings=settings(retry)
    ) as session:
        assert len(server.requests) == 0
        if summary:
            assert (await session.compact())["summary"] == summary
        else:
            # Nothing is left to try, so the compaction fails.
            with pytest.raises(CompactionError, match="could not be summarized"):
                await session.compact()
    assert len(server.requests) == requests


async def test_as_many_retries_as_one_likes_cost_nothing_before_they_happen(
    server: FakeServer,
) -> None:
    refuse(server, 1)
    server.reply(*anthropic_reply("The answer"))
    events: list[AgentEvent] = []
    async with await create_agent_session(
        settings=settings({"maxRetries": 10**15})
    ) as session:
        session.subscribe(events.append)
        await session.prompt("Hi")
        assert session.last_assistant_text == "The answer"
        assert session._retry_seconds(10**15) == 60
    assert waits(events) == [(1, 10**15, 1)]
