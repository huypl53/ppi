"""`httpIdleTimeoutMs`: how long a provider may send nothing before ppi gives up (#68).

As in pi 1.11.0: the longest time without any byte, before the headers or between two
parts of the body. It is not a limit on the whole answer. `0` and `"disabled"` turn it
off. The default is 300000, as in pi.
"""

import asyncio
import json
import re
import time
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply
from test_cli import run
from test_retry import outline
from test_retry_settings import waits
from test_sessions import read

from ppi import (
    AgentEvent,
    ExtensionAPI,
    SettingsError,
    StreamEvent,
    create_agent_session,
)

MS = 150
"""The idle timeout of the tests: long enough for a request to arrive, short for CI."""

LONG = 0.6
"""Longer than four timeouts, and a short wait for a test."""


SOON = 10
"""Far below the default of 300 seconds, also on a busy machine."""


def settings(**more: Any) -> dict[str, Any]:
    return {"httpIdleTimeoutMs": MS, **more}


def errors(path: Path) -> list[str]:
    """The error message of each failed answer in the session."""
    return [
        entry["message"]["errorMessage"]
        for entry in read(path)
        if entry["type"] == "message" and entry["message"].get("stopReason") == "error"
    ]


def retried(events: list[AgentEvent]) -> list[tuple[int, int, int]]:
    return waits(events)


async def test_a_provider_that_is_silent_from_the_start_is_tried_again(
    server: FakeServer,
) -> None:
    """The scenario: headers, then nothing. The timeout counts as transient, and the
    request is sent again within `retry.maxRetries`."""
    silent = Barrier()
    server.reply(*anthropic_reply(silent))
    server.reply(*anthropic_reply("Second time right"))
    events: list[AgentEvent] = []
    start = time.monotonic()
    async with await create_agent_session(
        settings=settings(retry={"baseDelayMs": 1})
    ) as session:
        session.subscribe(events.append)
        await session.prompt("Hi")
        path = session.session_file
        assert path
    assert time.monotonic() - start < SOON
    assert session.last_assistant_text == "Second time right"
    assert len(server.requests) == 2
    assert silent.reached.is_set()
    # The first answer failed after the idle timeout, and was taken out of the context.
    assert outline(read(path)[5:])[-3:] == ["error", "context_edit", "stop"]
    assert retried(events) == [(1, 3, 1)]
    (message,) = errors(path)
    assert message.startswith("Anthropic sent nothing for 0.15 seconds.")


async def test_a_provider_that_falls_silent_in_the_middle_is_tried_again(
    server: FakeServer,
) -> None:
    """Text arrives, then nothing. The text that came is kept, as a failed answer."""
    silent = Barrier()
    server.reply(*anthropic_reply("Half a", silent))
    server.reply(*anthropic_reply("Whole"))
    events: list[AgentEvent] = []
    async with await create_agent_session(
        settings=settings(retry={"baseDelayMs": 1})
    ) as session:
        session.subscribe(events.append)
        await session.prompt("Hi")
        path = session.session_file
        assert path
    assert session.last_assistant_text == "Whole"
    assert len(server.requests) == 2
    assert retried(events) == [(1, 3, 1)]
    failed = [
        entry["message"]
        for entry in read(path)
        if entry["type"] == "message" and entry["message"].get("stopReason") == "error"
    ]
    assert [m["errorMessage"] for m in failed] == [
        "Anthropic sent nothing for 0.15 seconds. The connection may have been lost "
        "without either side being told, such as after a sleep. If this model thinks for "
        "that long before it answers, raise httpIdleTimeoutMs in the settings."
    ]
    assert [m["content"] for m in failed] == [[{"type": "text", "text": "Half a"}]]


async def test_after_the_last_retry_the_error_names_the_timeout(
    server: FakeServer,
) -> None:
    """After the last retry the error says that the provider sent nothing for that long,
    not `ReadTimeout` with the advice to check the network."""
    for _ in range(4):
        server.reply(*anthropic_reply(Barrier()))
    events: list[AgentEvent] = []
    async with await create_agent_session(settings=settings()) as session:
        session.subscribe(events.append)
        await session.prompt("Hi")
        path = session.session_file
        assert path
    assert len(server.requests) == 4
    assert retried(events) == [(1, 3, 1), (2, 3, 2), (3, 3, 4)]
    assert all(
        m.startswith("Anthropic sent nothing for 0.15 seconds.") for m in errors(path)
    )
    assert len(errors(path)) == 4
    last = read(path)[-1]["message"]
    assert last["stopReason"] == "error"
    assert "ReadTimeout" not in last["errorMessage"]
    assert "Check the network" not in last["errorMessage"]
    assert events[-1] == {"type": "agent_settled", "aborted": False, "isOutage": True}


async def test_an_answer_longer_than_the_timeout_that_never_pauses_is_complete(
    server: FakeServer,
) -> None:
    """The counter-case: it is not a limit on the whole answer."""
    idle = 1.0

    class Tick(Barrier):
        """Hold for a fifth of the timeout. A busy machine makes this longer."""

        def hold(self) -> None:
            self.reached.set()
            time.sleep(idle / 5)

    words = "one two three four five six seven eight".split()
    # Longer than the timeout in all, with a pause before each word that is far below it.
    reply = [part for word in words for part in (Tick(), word + " ")]
    server.reply(*anthropic_reply(*reply))
    events: list[AgentEvent] = []
    start = time.monotonic()
    async with await create_agent_session(
        settings={"httpIdleTimeoutMs": idle * 1000}
    ) as session:
        session.subscribe(events.append)
        await session.prompt("Hi")
        path = session.session_file
        assert path
    # Longer than the timeout, so a limit on the whole answer would have cut it.
    assert time.monotonic() - start > idle
    assert session.last_assistant_text == " ".join(words) + " "
    assert len(server.requests) == 1
    assert not retried(events)
    assert errors(path) == []
    assert read(path)[-1]["message"]["stopReason"] == "stop"


@pytest.mark.parametrize("value", [0, "disabled", " disabled "])
async def test_zero_or_disabled_turns_it_off(server: FakeServer, value: object) -> None:
    """The counter-case: with it off, a long silence is waited out."""
    silent = Barrier()
    server.reply(*anthropic_reply("Kept waiting for ", silent))
    events: list[AgentEvent] = []

    async def release() -> None:
        assert await asyncio.to_thread(silent.reached.wait, 5)
        await asyncio.sleep(LONG)
        silent.release()

    async with await create_agent_session(
        settings={"httpIdleTimeoutMs": value}
    ) as session:
        session.subscribe(events.append)
        async with asyncio.timeout(10):
            await asyncio.gather(session.prompt("Hi"), release())
        path = session.session_file
        assert path
    assert session.last_assistant_text == "Kept waiting for "
    assert len(server.requests) == 1
    assert not retried(events)
    assert read(path)[-1]["message"]["stopReason"] == "stop"


@pytest.mark.parametrize(
    "value",
    ["DISABLED", "disabled"],
)
async def test_pi_reads_disabled_in_any_case(server: FakeServer, value: object) -> None:
    """As in pi's `parseHttpIdleTimeoutMs`, `"disabled"` is trimmed and not case-sensitive."""
    server.reply(*anthropic_reply("Fine"))
    async with await create_agent_session(
        settings={"httpIdleTimeoutMs": value}
    ) as session:
        await session.prompt("Hi")
        assert session.last_assistant_text == "Fine"


@pytest.mark.parametrize(
    "value",
    [-1, "soon", "", True, None, "1 000", -0.5, [1], {"a": 1}, float("nan")],
)
async def test_a_wrong_value_is_an_error_at_the_start_that_names_the_setting(
    server: FakeServer, value: object
) -> None:
    with pytest.raises(SettingsError, match="httpIdleTimeoutMs"):
        await create_agent_session(settings={"httpIdleTimeoutMs": value})
    assert server.requests == []


async def test_pi_accepts_a_number_as_text_and_rounds_down(server: FakeServer) -> None:
    """As in pi's `parseHttpIdleTimeoutMs`: `"1500"` and `1500.7` are 1500 ms."""
    server.reply(*anthropic_reply("Fine"))
    async with await create_agent_session(
        settings={"httpIdleTimeoutMs": "1500.7"}
    ) as session:
        await session.prompt("Hi")
        assert session.last_assistant_text == "Fine"


def test_print_mode_tries_again_and_names_the_timeout(server: FakeServer) -> None:
    """With the setting in `~/.ppi/settings.json`, `ppi -p` tries again."""
    folder = Path.home() / ".ppi"
    folder.mkdir(parents=True)
    (folder / "settings.json").write_text(
        json.dumps({"httpIdleTimeoutMs": MS, "retry": {"baseDelayMs": 1}})
    )
    server.reply(*anthropic_reply("Half", Barrier()))
    server.reply(*anthropic_reply("Whole"))
    result = run("-p", "Hi")
    # As with any failed answer, the text that came before it stays on stdout.
    assert (result.returncode, result.stdout) == (0, "Half\nWhole\n"), result.stderr
    assert len(server.requests) == 2
    assert re.search(r"sent nothing for 0\.15 seconds", result.stderr), result.stderr
    assert "incomplete" in result.stderr


def test_print_mode_refuses_a_wrong_value(server: FakeServer) -> None:
    folder = Path.home() / ".ppi"
    folder.mkdir(parents=True)
    (folder / "settings.json").write_text(json.dumps({"httpIdleTimeoutMs": "soon"}))
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert "httpIdleTimeoutMs" in result.stderr
    assert "Traceback" not in result.stderr
    assert server.requests == []


def write(value: object) -> None:
    folder = Path.home() / ".ppi"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.json").write_text(json.dumps({"httpIdleTimeoutMs": value}))


async def test_reload_applies_a_change_and_refuses_a_wrong_value(
    server: FakeServer,
) -> None:
    """As with `retry`: `/reload` picks up a change to the setting."""
    write(MS * 100)
    events: list[AgentEvent] = []
    async with await create_agent_session(discover=True) as session:
        session.subscribe(events.append)
        # A wrong value is refused, and the session keeps the old one.
        write("soon")
        with pytest.raises(SettingsError, match="httpIdleTimeoutMs"):
            await session.reload()
        assert server.requests == []

        # A short value applies from the next request on: the silence is cut and
        # the request is sent again.
        write(MS)
        await session.reload()
        server.reply(*anthropic_reply(Barrier()))
        server.reply(*anthropic_reply("Cut short"))
        start = time.monotonic()
        await session.prompt("Hi")
        assert time.monotonic() - start < SOON
        assert session.last_assistant_text == "Cut short"
        assert len(server.requests) == 2
        assert retried(events) == [(1, 3, 1)]


async def test_a_provider_that_streams_through_an_extension_honours_it(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The setting also holds for a provider with `stream_simple`."""
    monkeypatch.setenv("ACME_KEY", "key-of-acme")

    async def stream(request: Any) -> AsyncGenerator[StreamEvent]:
        yield {"type": "text_delta", "delta": "Half"}
        await asyncio.Event().wait()

    def extension(api: ExtensionAPI) -> None:
        api.register_provider(
            "acme",
            {"apiKey": "$ACME_KEY", "api": "acme-chat", "models": [{"id": "m"}]},
            stream_simple=stream,
        )

    events: list[AgentEvent] = []
    async with await create_agent_session(
        model="acme/m",
        extensions=[extension],
        settings=settings(retry={"maxRetries": 1, "baseDelayMs": 1}),
    ) as session:
        session.subscribe(events.append)
        await session.prompt("Hi")
        path = session.session_file
        assert path
    assert retried(events) == [(1, 1, 1)]
    (message,) = [e for e in errors(path) if "sent nothing" in e][-1:]
    assert message == "acme sent nothing for 0.15 seconds."
