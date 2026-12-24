import asyncio
import json
import re
import signal
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from fake_server import (
    MESSAGE_START,
    Barrier,
    Drop,
    FakeServer,
    anthropic_block,
    anthropic_reply,
    anthropic_text,
    anthropic_tools,
    openai_chunk,
    openai_reply,
    responses_item,
    responses_message,
    responses_reply,
    responses_start,
    sse,
)
from real_pi import run_pi
from test_abort import HOW, NO_USAGE, stop
from test_cli import PPI, run
from test_sessions import Entry, read

from ppi import AgentEvent, AgentSession, create_agent_session

type Parts = list[str | Barrier]


@dataclass
class Api:
    model: str
    answer: Callable[[str], Parts]
    half: Parts
    """The beginning of an answer, with the text "Ha"."""

    def error(self, code: str, message: str) -> str:
        """An error in the middle of a stream."""
        if self.model.startswith("anthropic"):
            error = {"type": code, "code": code, "message": message}
            return sse({"type": "error", "error": error})
        if self.model.startswith("openai"):
            return sse({"type": "error", "code": code, "message": message})
        return f"data: {json.dumps({'error': {'code': code, 'message': message}})}\n\n"


HALF = responses_item(0, responses_message("msg_1", "Half"))
APIS = [
    Api(
        "anthropic/claude-opus-5-6",
        lambda text: anthropic_reply(text),
        [MESSAGE_START, *anthropic_text(0, "Ha")],
    ),
    Api(
        "local/local-1",
        lambda text: openai_reply(text),
        [openai_chunk({"content": "Ha"})],
    ),
    Api(
        "openai/gpt-6-luna",
        lambda text: responses_reply(responses_message("msg_2", text)),
        [responses_start(), *HALF[:2]],
    ),
]
EVERY_API = pytest.mark.parametrize("api", APIS, ids=["anthropic", "chat", "responses"])


@pytest.fixture
def settings(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-key")
    local = {"baseUrl": f"{server.url}/v1", "apiKey": "$OPENAI_API_KEY"}
    return {"providers": {"local": local, "openai": {"baseUrl": f"{server.url}/v1"}}}


def entries(session: AgentSession) -> list[Entry]:
    """What follows the first message of the user."""
    assert session.session_file
    return read(session.session_file)[5:]


def outline(found: list[Entry]) -> list[str]:
    return [
        entry["message"].get("stopReason", entry["message"]["role"])
        if entry["type"] == "message"
        else entry["type"]
        for entry in found
    ]


def check_edits(found: list[Entry]) -> None:
    """Each edit takes out the failed answer right before it."""
    for before, entry in zip(found, found[1:], strict=False):
        assert entry["parentId"] == before["id"]
        if entry["type"] == "context_edit":
            assert (entry["targetId"], entry["replacement"]) == (before["id"], None)


def refusal(message: str, code: str | None = None) -> str:
    return json.dumps({"error": {"message": message, "type": code, "code": code}})


@EVERY_API
@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ((429, refusal("Slow down")), "error 429: Slow down"),
        # Its text alone looks like a full context, or an empty account.
        ((429, refusal("Too many tokens per minute")), "Too many tokens"),
        ((429, refusal("Upgrade at https://x.com/settings/billing")), "Upgrade at"),
        ((500, refusal("dummy-key")), "error 500: [API key]"),
        ((503, "<html>Try later"), "error 503: <html>Try later"),
        ((529, refusal("Overloaded")), "error 529: Overloaded"),
        ((200, ("overloaded_error", "Overloaded")), "Overloaded"),
        ((200, ("rate_limit_exceeded", "Wait")), "Wait"),
        ((200, ("502", "Oops")), "Oops"),
        ((200, ("1302", "Rate limit reached")), "Rate limit reached"),
        ((200, ("server_error", "Oops")), "Oops"),
        ((200, ("tokens", "The rate increased too quickly")), "too quickly"),
        # The status and the name of the error count more than words in its text.
        ((429, refusal("Slow down", "invalid_request_error")), "Slow down"),
        ((400, refusal("Wait", "rate_limit_exceeded")), "error 400: Wait"),
        ((403, refusal("Rate limit exceeded, retry later")), "error 403: Rate limit"),
        ((503, "Busy. See the page about usage limits"), "error 503: Busy"),
        ((200, None), "stream ended before the reply did"),
        ((200, Drop()), "peer closed connection"),
    ],
    ids=lambda value: str(value[0]) if isinstance(value, tuple) else None,
)
async def test_brief_failure_is_retried(
    server: FakeServer,
    settings: dict[str, Any],
    api: Api,
    failure: tuple[int, Any],
    reason: str,
) -> None:
    status, detail = failure
    if isinstance(detail, tuple):
        detail = api.error(*detail)
    parts = [detail] if detail else []
    server.reply(*(api.half if status == 200 else []), *parts, status=status)
    server.reply(*api.answer("Fine"))
    events: list[AgentEvent] = []
    async with await create_agent_session(
        model=api.model, settings=settings
    ) as session:
        session.subscribe(events.append)
        await session.prompt("Hi")
        assert session.last_assistant_text == "Fine"
        # As in pi, the conversation no longer has the failed answer.
        assert [m["role"] for m in session.messages] == ["system", "user", "assistant"]
        found = entries(session)
    first, second = server.requests
    assert first == second
    assert outline(found) == ["error", "context_edit", "stop"]
    check_edits(found)
    failed = found[0]["message"]
    assert reason in failed["errorMessage"]
    texts = [block["text"] for block in failed["content"]]
    assert texts == (["Ha"] if status == 200 else [])
    assert "dummy-key" not in json.dumps([found, events])
    told = [event["type"] for event in events if event["type"] != "message_update"]
    assert told == [
        *("agent_start", "turn_start", *["message_start", "message_end"] * 3),
        *("turn_end", "agent_end", "auto_retry_start"),
        *("agent_start", "turn_start", "message_start", "message_end"),
        *("auto_retry_end", "turn_end", "agent_end", "agent_settled"),
    ]
    assert [e["willRetry"] for e in events if e["type"] == "agent_end"] == [True, False]
    assert [e for e in events if e["type"].startswith("auto_retry")] == [
        {
            "type": "auto_retry_start",
            "attempt": 1,
            "maxAttempts": 3,
            "delayMs": 1,
            "errorMessage": failed["errorMessage"],
        },
        {"type": "auto_retry_end", "success": True, "attempt": 1},
    ]


@EVERY_API
async def test_lasting_outage_ends_after_three_retries_with_growing_delays(
    server: FakeServer, settings: dict[str, Any], api: Api
) -> None:
    for number in range(4):
        server.reply(refusal(f"Busy {number}"), status=503)
    server.reply(*api.answer("Fine"))
    events: list[AgentEvent] = []
    async with await create_agent_session(
        model=api.model, settings=settings
    ) as session:
        session.subscribe(events.append)
        await session.prompt("Hi")
        found = entries(session)
        assert session.messages[-1] == found[-1]["message"]
        assert len(server.requests) == 4
        # The next prompt has its own retries.
        await session.prompt("Again")
        assert session.last_assistant_text == "Fine"
    assert outline(found) == [*["error", "context_edit"] * 3, "error"]
    check_edits(found)
    texts = [e["message"]["errorMessage"][-6:] for e in found if "message" in e]
    assert texts == ["Busy 0", "Busy 1", "Busy 2", "Busy 3"]
    delays = [e["delayMs"] for e in events if e["type"] == "auto_retry_start"]
    assert delays == [1, 2, 4]
    assert [e for e in events if e["type"] == "auto_retry_end"] == [
        {
            "type": "auto_retry_end",
            "success": False,
            "attempt": 3,
            "finalError": found[-1]["message"]["errorMessage"],
        }
    ]


async def test_unreachable_provider_is_retried(
    settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:1")
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("Hi")
        assert outline(entries(session)) == [*["error", "context_edit"] * 3, "error"]


@EVERY_API
@pytest.mark.parametrize(
    ("status", "message", "code", "advice"),
    [
        (401, "Bad dummy-key", None, "Check the key in {key}"),
        (403, "No access", None, "Check the key in {key}"),
        (400, "At most 500 tools, not 503", None, "Check the model and"),
        (404, "No such model", None, "Check the model and"),
        (429, "Come back in May", "insufficient_quota", "plan and billing"),
        (400, "Your credit balance is too low", None, "plan and billing"),
        (402, "Insufficient Balance", None, "plan and billing"),
        (400, "prompt is too long: 9 tokens > 8 maximum", None, "Start a new one"),
        (400, "Too much", "context_length_exceeded", "Start a new one"),
        (413, "Too large", "request_too_large", "Start a new one"),
        (302, "Moved", None, ""),
        (501, "Not here", None, ""),
        (200, "Come back in May", "insufficient_quota", "plan and billing"),
        (200, "Too much", "context_length_exceeded", "Start a new one"),
        (200, "At most 500 tools", "invalid_request_error", "Check the model and"),
        (200, "The rate limit timed out", "invalid_request_error", "Check the model"),
        (200, "Session terminated", "authentication_error", "Check the key in {key}"),
        (400, "Rate limit is not a field", "invalid_request_error", "Check the model"),
        (429, "Monthly usage limit reached", None, "plan and billing"),
        (407, "Who are you?", None, "Check the settings of your proxy"),
        (200, "Server error in your input", "400", "Check the model and"),
    ],
)
async def test_failure_that_would_come_again_is_only_explained(
    server: FakeServer,
    settings: dict[str, Any],
    api: Api,
    status: int,
    message: str,
    code: str | None,
    advice: str,
) -> None:
    if status == 200:
        server.reply(*api.half, api.error(str(code), message))
    else:
        server.reply(refusal(message, code), status=status)
    server.reply(*api.answer("Fine"))
    events: list[AgentEvent] = []
    async with await create_agent_session(
        model=api.model, settings=settings
    ) as session:
        session.subscribe(events.append)
        await session.prompt("Hi")
        found = entries(session)
        assert outline(found) == ["error"]
        await session.prompt("Again")
        assert session.last_assistant_text == "Fine"
    error = found[0]["message"]["errorMessage"]
    assert message.replace("dummy-key", "[API key]") in error
    is_anthropic = api.model.startswith("anthropic")
    key = "ANTHROPIC_API_KEY" if is_anthropic else "OPENAI_API_KEY"
    assert advice.format(key=key) in error
    if not advice:
        assert error.endswith(message)
    assert not [e for e in events if e["type"].startswith("auto_retry")]


# From pi's own list.
@EVERY_API
@pytest.mark.parametrize(
    "text",
    [
        *("fetch failed", "socket hang up", "read ECONNRESET", "getaddrinfo ENOTFOUND"),
        *("other side closed", "socket connection was closed", "HTTP/2 stream failed"),
        *("Throttling error: wait", "Upstream returned 502", "ended without a reply"),
        *("model is at capacity", "Service is temporarily unavailable", "retry delay"),
    ],
)
async def test_brief_failure_is_known_by_its_text(
    server: FakeServer, settings: dict[str, Any], api: Api, text: str
) -> None:
    server.reply(*api.half, api.error("x", text))
    server.reply(*api.answer("Fine"))
    async with await create_agent_session(
        model=api.model, settings=settings
    ) as session:
        await session.prompt("Hi")
        assert outline(entries(session)) == ["error", "context_edit", "stop"]


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ({"type": "overloaded_error"}, "Anthropic error: {'type': 'overloaded_error'}"),
        ("overloaded", "Anthropic error: overloaded"),
    ],
)
async def test_anthropic_error_without_a_message_is_retried(
    server: FakeServer, settings: dict[str, Any], error: object, expected: str
) -> None:
    server.reply(MESSAGE_START, sse({"type": "error", "error": error}))
    server.reply(*anthropic_reply("Fine"))
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("Hi")
        found = entries(session)
    assert outline(found) == ["error", "context_edit", "stop"]
    assert found[0]["message"]["errorMessage"] == expected


@pytest.mark.parametrize(("status", "retries"), [(407, 0), (403, 0), (503, 3)])
async def test_only_a_brief_failure_of_a_proxy_is_retried(
    server: FakeServer,
    settings: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    retries: int,
) -> None:
    server.proxy_status = status
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://provider.invalid")
    monkeypatch.setenv("HTTPS_PROXY", server.url)
    monkeypatch.setenv("NO_PROXY", "")
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("Hi")
        found = entries(session)
    assert outline(found) == [*["error", "context_edit"] * retries, "error"]
    assert len(server.requests) == retries + 1
    error = found[-1]["message"]["errorMessage"]
    assert str(status) in error
    assert "Check the settings of your proxy" in error


@EVERY_API
@pytest.mark.parametrize("is_stream", [True, False])
async def test_long_error_is_cut_after_the_key_is_removed(
    server: FakeServer, settings: dict[str, Any], api: Api, is_stream: bool
) -> None:
    # The key is where the text is cut, and what tells the kind comes after it.
    prefix = "x" * 995
    text = f"{prefix}dummy-key{'y' * 3_000_000}"
    if is_stream:
        server.reply(*api.half, api.error("insufficient_quota", text))
    else:
        server.reply(refusal(text, "insufficient_quota"), status=429)
    async with await create_agent_session(
        model=api.model, settings=settings
    ) as session:
        await session.prompt("Hi")
        (failed,) = entries(session)
    error = failed["message"]["errorMessage"]
    assert len(error) < 1300
    assert "dummy" not in error
    assert re.search(r"\.\.\. \[[\d,]+ more characters\]", error)
    assert "plan and billing" in error


@EVERY_API
async def test_error_that_is_no_text_is_an_answer_too(
    server: FakeServer, settings: dict[str, Any], api: Api
) -> None:
    type_ = "text/plain; charset=base64"
    server.reply("Busy", status=503, content_type=type_)
    server.reply(*api.answer("Fine"))
    async with await create_agent_session(
        model=api.model, settings=settings
    ) as session:
        await session.prompt("Hi")
        found = entries(session)
    assert outline(found) == ["error", "context_edit", "stop"]
    assert found[0]["message"]["errorMessage"].endswith("error 503: Busy")


async def test_endpoint_without_a_key_is_told_how_to_get_one(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    del settings["providers"]["local"]["apiKey"]
    server.reply(refusal("Who are you?"), status=401)
    async with await create_agent_session(
        model="local/local-1", settings=settings
    ) as session:
        await session.prompt("Hi")
        error = entries(session)[0]["message"]["errorMessage"]
    assert error.endswith("Name the variable with its key in providers.local.apiKey.")


async def test_tools_run_once(server: FakeServer, settings: dict[str, Any]) -> None:
    count = {"command": "echo x >> ran"}
    server.reply(*anthropic_tools(("bash", count)))
    server.reply("Busy", status=503)
    # All of the call has arrived when the connection breaks.
    call = {"type": "tool_use", "id": "toolu_9", "name": "bash", "input": count}
    server.reply(MESSAGE_START, *anthropic_block(0, call), Drop())
    server.reply(*anthropic_tools(("bash", count), first_id=1))
    server.reply("Busy", status=503)
    server.reply(*anthropic_reply("Fine"))
    events: list[AgentEvent] = []
    async with await create_agent_session(settings=settings) as session:
        session.subscribe(events.append)
        await session.prompt("Hi")
        assert session.last_assistant_text == "Fine"
        found = entries(session)
        # The failed answers cost money too.
        spent = [
            e["message"]["usage"] for e in found if "usage" in e.get("message", "")
        ]
        assert session.usage["output"] == sum(usage["output"] for usage in spent)
        assert len(spent) == 6
    assert outline(found) == [
        *("toolUse", "toolResult", "error", "context_edit", "error", "context_edit"),
        *("toolUse", "toolResult", "error", "context_edit", "stop"),
    ]
    check_edits(found)
    assert await asyncio.to_thread(Path("ran").read_text, "utf-8") == "x\nx\n"
    # An answer in between starts the count again.
    attempts = [e["attempt"] for e in events if e["type"] == "auto_retry_start"]
    assert attempts == [1, 2, 1]
    ends = [e["messages"] for e in events if e["type"] == "agent_end"]
    assert [len(messages) for messages in ends] == [5, 1, 3, 1]


@HOW
@EVERY_API
async def test_wait_can_be_interrupted(
    server: FakeServer,
    settings: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    api: Api,
    how: str,
) -> None:
    monkeypatch.setattr("ppi._session.RETRY_SECONDS", 60)
    server.reply("Busy", status=503)
    server.reply(*api.answer("Fine"))
    events: list[AgentEvent] = []
    waiting = asyncio.Event()

    def listener(event: AgentEvent) -> None:
        events.append(event)
        if event["type"] == "auto_retry_start":
            waiting.set()

    async with await create_agent_session(
        model=api.model, settings=settings
    ) as session:
        session.subscribe(listener)
        prompt = asyncio.create_task(session.prompt("Hi"))
        await asyncio.wait_for(waiting.wait(), 5)
        async with asyncio.timeout(1):
            await stop(session, prompt, how)
        found = entries(session)
        assert len(server.requests) == 1
        if how != "close":
            await session.prompt("Again")
            assert session.last_assistant_text == "Fine"
    assert outline(found) == ["error", "context_edit", "aborted"]
    check_edits(found)
    last = found[-1]["message"]
    assert (last["content"], last["errorMessage"]) == ([], "This operation was aborted")
    assert last["usage"]["cost"] == NO_USAGE["cost"]
    assert {
        "type": "auto_retry_end",
        "success": False,
        "attempt": 1,
        "finalError": "Retry cancelled",
    } in events
    assert {"type": "agent_settled", "aborted": True} in events


async def test_model_can_be_changed_during_the_wait(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    server.reply("Busy", status=503)
    server.reply(*openai_reply("Fine"))
    async with await create_agent_session(settings=settings) as session:

        def listener(event: AgentEvent) -> None:
            if event["type"] == "auto_retry_start":
                session.set_model("local/local-1")

        session.subscribe(listener)
        await session.prompt("Hi")
        assert session.last_assistant_text == "Fine"
        assert outline(entries(session)) == [
            *("error", "context_edit", "model_change"),
            *("thinking_level_change", "stop"),
        ]
    assert server.requests[1].path == "/v1/chat/completions"


async def test_failing_listener_leaves_the_failed_answer_out(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    server.reply("Busy", status=503)
    async with await create_agent_session(settings=settings) as session:

        def listener(event: AgentEvent) -> None:
            if event["type"] == "auto_retry_start":
                raise ZeroDivisionError

        session.subscribe(listener)
        with pytest.raises(ZeroDivisionError):
            await session.prompt("Hi")
        assert outline(entries(session)) == ["error", "context_edit"]


def test_print_mode_tells_about_a_retry_on_stderr(server: FakeServer) -> None:
    server.reply(MESSAGE_START, *anthropic_text(0, "Half an"), Drop())
    server.reply(*anthropic_reply("An answer"))
    started = time.monotonic()
    result = run("-p", "Hi")
    assert time.monotonic() - started > 2
    assert (result.returncode, result.stdout) == (0, "Half an\nAn answer\n")
    incomplete, retry = result.stderr.splitlines()
    assert incomplete == "The text above is incomplete, because the request failed."
    assert re.match(r"Retrying in 2 s \(1 of 3\): The request to Anth.* failed:", retry)


def test_print_mode_says_nothing_about_text_that_never_came(
    server: FakeServer,
) -> None:
    server.reply(MESSAGE_START, *anthropic_text(0), Drop())
    server.reply(*anthropic_reply("An answer"))
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "An answer\n")
    assert "incomplete, because" not in result.stderr


def test_run_goes_on_if_nobody_reads_its_notices(server: FakeServer) -> None:
    server.reply(MESSAGE_START, *anthropic_text(0, "Half an"), Drop())
    server.reply(*anthropic_reply("An answer"))
    with subprocess.Popen(
        [PPI, "-p", "Hi", "--usage"], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as process:
        assert process.stdout
        assert process.stderr
        process.stderr.close()
        assert process.stdout.read() == b"Half an\nAn answer\n"
    assert process.returncode == 0


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
def test_signal_ends_the_wait(
    server: FakeServer, tmp_path: Path, number: signal.Signals
) -> None:
    server.reply("Busy", status=503)
    with subprocess.Popen(
        [PPI, "-p", "Hi"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        # Shells start jobs in the background with it ignored.
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
    ) as process:
        assert process.stderr
        assert b"Retrying in 2 s (1 of 3)" in process.stderr.readline()
        started = time.monotonic()
        process.send_signal(number)
        out, _ = process.communicate(timeout=10)
        assert time.monotonic() - started < 1.5
    assert out == b""
    expected = -signal.SIGINT if number == signal.SIGINT else 128 + number
    assert process.returncode == expected
    (path,) = (tmp_path / "home" / ".ppi" / "sessions").glob("*/*.jsonl")
    assert outline(read(path)[5:]) == ["error", "context_edit", "aborted"]


def said(body: dict[str, Any]) -> list[tuple[str, str]]:
    """What ppi and pi both send to Anthropic, whatever else pi adds."""
    return [
        (message["role"], block.get("text", block["type"]))
        for message in body["messages"]
        if message["role"] != "system"
        for block in message["content"]
    ]


@EVERY_API
async def test_context_is_the_same_wherever_the_session_goes_on(
    server: FakeServer,
    settings: dict[str, Any],
    api: Api,
    pi: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    folder = tmp_path / "home" / ".ppi"
    folder.mkdir()
    (folder / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    server.reply(*api.half, Drop())
    server.reply("Busy", status=503)
    server.reply(*api.answer("Fine"))
    async with await create_agent_session(
        model=api.model, settings=settings
    ) as session:
        await session.prompt("One")
        # The last attempt fails too, and is not taken out.
        for _ in range(4):
            server.reply(*api.half, Drop())
        await session.prompt("Two")
        path = session.session_file
        assert path
        assert outline(entries(session)) == [
            *["error", "context_edit"] * 2,
            *("stop", "user", *["error", "context_edit"] * 3, "error"),
        ]
        saved = path.read_bytes()
        server.reply(*api.answer("Live"))
        await session.prompt("Three")
    second, live = server.requests[3].body, server.requests[-1].body
    text = json.dumps(live)
    assert "Fine" in text
    assert "Ha" not in re.findall(r'"text": "(\w+)', text)
    path.write_bytes(saved)

    server.reply(*api.answer("More"))
    # Copied first, because then the fork is the latest session.
    forked = await asyncio.to_thread(run, "--fork", str(path), "-p", "Three", typed="3")
    assert (forked.returncode, forked.stdout) == (0, "More\n"), forked.stderr
    assert server.requests[-1].body == live

    server.reply(*api.answer("More"))
    earlier = await asyncio.to_thread(run, "--fork", str(path), "-p", "Two", typed="2")
    assert earlier.returncode == 0, earlier.stderr
    assert server.requests[-1].body == second

    for copy in path.parent.glob("*.jsonl"):
        if copy != path:
            copy.unlink()
    server.reply(*api.answer("More"))
    resumed = await asyncio.to_thread(run, "-c", "-p", "Three")
    assert (resumed.returncode, resumed.stdout) == (0, "More\n"), resumed.stderr
    assert server.requests[-1].body == live
    assert path.read_bytes().startswith(saved)

    if not api.model.startswith("anthropic"):
        return
    path.write_bytes(saved)
    server.reply(*anthropic_reply("Pi here"))
    found, home = pi
    arguments = ("--session", str(path), "-p", "Three")
    answer = asyncio.to_thread(
        run_pi, found, home, tmp_path / "project", server, *arguments
    )
    assert "Pi here" in await answer
    assert said(server.requests[-1].body) == said(live)
    assert path.read_bytes().startswith(saved)
