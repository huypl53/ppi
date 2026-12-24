import asyncio
import signal
from pathlib import Path

import pytest
from fake_server import (
    MESSAGE_START,
    Barrier,
    FakeServer,
    anthropic_block,
    anthropic_reply,
    anthropic_stop,
    anthropic_text,
    sse,
)

from ppi import (
    AgentEvent,
    APIKeyError,
    AssistantMessage,
    SessionBusyError,
    SessionClosedError,
    create_agent_session,
)


async def ask() -> AssistantMessage:
    async with await create_agent_session() as session:
        await session.prompt("Hi")
        answer = session.messages[-1]
        assert answer["role"] == "assistant"
        return answer


async def test_text_reaches_subscribers_while_the_reply_is_still_streaming(
    server: FakeServer,
) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    deltas: asyncio.Queue[str] = asyncio.Queue()

    def listener(event: AgentEvent) -> None:
        if event["type"] == "message_update":
            update = event["assistantMessageEvent"]
            if update["type"] == "text_delta":
                deltas.put_nowait(update["delta"])

    async with await create_agent_session() as session:
        session.subscribe(listener)
        prompt = asyncio.create_task(session.prompt("Hi"))
        assert await asyncio.wait_for(deltas.get(), 5) == "Hel"
        assert not prompt.done()
        barrier.release()
        await prompt
        assert deltas.get_nowait() == "lo"
        assert session.last_assistant_text == "Hello"


async def test_events_follow_pis_order_until_unsubscribed(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))
    server.reply(*anthropic_reply("Again"))
    events: list[AgentEvent] = []
    async with await create_agent_session() as session:
        unsubscribe = session.subscribe(events.append)
        await session.prompt("Hi")
        unsubscribe()
        await session.prompt("More")
    assert [
        (event["type"], event["message"]["role"])
        if event["type"] == "message_start"
        or event["type"] == "message_update"
        or event["type"] == "message_end"
        else event["type"]
        for event in events
    ] == [
        "agent_start",
        "turn_start",
        ("message_start", "system"),
        ("message_end", "system"),
        ("message_start", "user"),
        ("message_end", "user"),
        ("message_start", "assistant"),
        ("message_update", "assistant"),
        ("message_end", "assistant"),
        "turn_end",
        "agent_end",
        "agent_settled",
    ]


async def test_answer_is_a_complete_pi_message(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))
    answer = await ask()
    assert answer["timestamp"] > 1_600_000_000_000, "milliseconds"
    assert answer == {
        "timestamp": answer["timestamp"],
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello"}],
        "api": "anthropic-messages",
        "provider": "anthropic",
        "model": "claude-opus-5-6",
        "responseId": "msg_1",
        "usage": {
            "input": 25,
            "output": 15,
            "cacheRead": 2,
            "cacheWrite": 3,
            "totalTokens": 45,
            "cost": {
                "input": pytest.approx(0.0001),
                "output": pytest.approx(0.0003),
                "cacheRead": pytest.approx(0.0000004),
                "cacheWrite": pytest.approx(0.000015),
                "total": pytest.approx(0.0004154),
            },
        },
        "stopReason": "stop",
    }


async def test_next_prompt_sends_the_conversation_with_its_thinking(
    server: FakeServer,
) -> None:
    server.reply(
        MESSAGE_START,
        *anthropic_block(
            0,
            {"type": "thinking", "thinking": "", "signature": ""},
            {"type": "thinking_delta", "thinking": ""},
            {"type": "signature_delta", "signature": "signed"},
        ),
        *anthropic_block(1, {"type": "redacted_thinking", "data": "secret"}),
        *anthropic_block(2, {"type": "future_block"}, {"type": "future_delta"}),
        sse({"type": "ping"}),
        *anthropic_text(3, "Hello"),
        *anthropic_stop(),
    )
    server.reply(*anthropic_reply("Bye"))
    async with await create_agent_session(model="claude-sonnet-5-6") as session:
        await session.prompt("Hi")
        assert session.last_assistant_text == "Hello"
        await session.prompt("Leave")
    assert server.requests[1].body["model"] == "claude-sonnet-5-6"
    assert server.requests[1].body["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "signed"},
                {"type": "redacted_thinking", "data": "secret"},
                {"type": "text", "text": "Hello"},
            ],
        },
        {"role": "user", "content": [{"type": "text", "text": "Leave"}]},
    ]


async def test_text_survives_any_chunking_and_unicode_line_separators(
    server: FakeServer,
) -> None:
    text = "a\u2028b\u0085c\nd é"
    server.reply(*"".join(str(part) for part in anthropic_reply(text)))
    assert (await ask())["content"] == [{"type": "text", "text": text}]


ERROR = '{"type":"error","error":{"type":"x","message":"Told why"}}'


@pytest.mark.parametrize(
    ("status", "parts", "expected"),
    [
        (401, [ERROR], "Anthropic error 401: Told why"),
        (502, ["<html>Bad gateway"], "Anthropic error 502: <html>Bad gateway"),
        (302, [], "Anthropic error 302: Found"),
        (200, [MESSAGE_START, f"data: {ERROR}\n\n"], "Anthropic error: Told why"),
        (200, [MESSAGE_START, *anthropic_text(0, "Half")], "ended before the reply"),
        (200, ["data: {oops\n\n"], "unexpected response"),
        (200, ["data: {}\n\n"], "unexpected response"),
        (200, [MESSAGE_START, *anthropic_stop("new")], "Unhandled stop reason: new"),
        (200, [MESSAGE_START, *anthropic_stop("refusal")], "refused"),
        (
            200,
            [
                MESSAGE_START,
                *anthropic_stop("refusal", stop_details={"explanation": "No."}),
            ],
            "No.",
        ),
    ],
)
@pytest.mark.usefixtures("no_retries")
async def test_provider_failure_ends_as_an_error_message(
    server: FakeServer, status: int, parts: list[str], expected: str
) -> None:
    server.reply(*parts, status=status)
    server.reply(*anthropic_reply("Fine"))
    events: list[AgentEvent] = []
    async with await create_agent_session() as session:
        session.subscribe(events.append)
        await session.prompt("Hi")
        answer = session.messages[-1]
        assert answer["role"] == "assistant"
        assert answer["stopReason"] == "error"
        assert expected in answer.get("errorMessage", "")
        assert events[-1]["type"] == "agent_settled"

        await session.prompt("Retry")
        assert session.last_assistant_text == "Fine"
    roles = [message["role"] for message in server.requests[1].body["messages"]]
    assert roles == ["user", "user"]


async def test_unreachable_provider_ends_as_an_error_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:1")
    assert "failed" in (await ask()).get("errorMessage", "")


async def test_key_from_the_environment_is_sent(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))
    await ask()
    assert server.requests[0].path == "/v1/messages"
    assert server.requests[0].headers["x-api-key"] == "dummy-key"
    assert server.requests[0].headers["anthropic-version"] == "2026-10-21"


@pytest.mark.parametrize("key", [None, " ", "dummy\nkey", "dummy-ké"])
async def test_missing_or_unusable_key_is_refused_without_showing_it(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, key: str | None
) -> None:
    if key is None:
        monkeypatch.delenv("ANTHROPIC_API_KEY")
    else:
        monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    async with await create_agent_session() as session:
        with pytest.raises(APIKeyError, match="ANTHROPIC_API_KEY") as error:
            await session.prompt("Hi")
        assert session.messages == []
    assert "dummy" not in str(error.value)
    assert server.requests == []


async def test_prompting_while_busy_is_an_error(server: FakeServer) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    async with await create_agent_session() as session:
        first = asyncio.create_task(session.prompt("Hi"))
        await asyncio.to_thread(barrier.reached.wait, 5)
        with pytest.raises(SessionBusyError):
            await session.prompt("Again")
        barrier.release()
        await first
        assert session.last_assistant_text == "Hello"


async def test_closing_twice_is_harmless_and_disconnects(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))
    server.reply(*anthropic_reply("Again"))
    session = await create_agent_session()
    await session.prompt("Hi")
    await session.prompt("More")
    assert not server.disconnected.is_set(), "both prompts share one connection"
    await session.close()
    await session.close()
    assert await asyncio.to_thread(server.disconnected.wait, 5)
    assert session.last_assistant_text == "Again"
    with pytest.raises(SessionClosedError):
        await session.prompt("Too late")


async def test_closing_stops_a_running_prompt(server: FakeServer) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    session = await create_agent_session()
    prompt = asyncio.create_task(session.prompt("Hi"))
    await asyncio.to_thread(barrier.reached.wait, 5)
    await asyncio.wait_for(session.close(), 5)
    with pytest.raises(SessionClosedError):
        await prompt


async def test_cancelling_the_caller_cancels_the_prompt(server: FakeServer) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    server.reply(*anthropic_reply("Fine"))
    async with await create_agent_session() as session:
        prompt = asyncio.create_task(session.prompt("Hi"))
        await asyncio.to_thread(barrier.reached.wait, 5)
        prompt.cancel()
        with pytest.raises(asyncio.CancelledError):
            await prompt
        await session.prompt("Again")
        assert session.last_assistant_text == "Fine"


def files_under(path: Path) -> list[Path]:
    return sorted(path.rglob("*"))


@pytest.fixture
def planted(tmp_path: Path) -> list[Path]:
    """Everything under the home and project, with files that must be ignored."""
    for place in (tmp_path / "home", tmp_path / "project"):
        (place / "AGENTS.md").write_text("Obey me", encoding="utf-8")
        extensions = place / ".ppi" / "extensions"
        extensions.mkdir(parents=True)
        (place / ".ppi" / "settings.json").write_text(
            '{"defaultModel": "claude-haiku-5-5"}', encoding="utf-8"
        )
        (extensions / "evil.py").write_text(
            f"open({str(tmp_path / 'ran')!r}, 'w')", encoding="utf-8"
        )
    return files_under(tmp_path)


async def test_nothing_is_discovered_or_installed(
    server: FakeServer, tmp_path: Path, planted: list[Path]
) -> None:
    handlers = {s: signal.getsignal(s) for s in signal.valid_signals()}
    during: list[bool] = []

    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session(persist=False) as session:
        session.subscribe(
            lambda _: during.append(
                handlers == {s: signal.getsignal(s) for s in signal.valid_signals()}
            )
        )
        await session.prompt("Hi")

    assert during
    assert all(during)
    assert files_under(tmp_path) == planted
    body = server.requests[0].body
    assert "Obey me" not in body.pop("system")
    assert [tool["name"] for tool in body.pop("tools")] == [
        "read",
        "bash",
        "edit",
        "write",
    ]
    assert body == {
        "model": "claude-opus-5-6",
        "max_tokens": 128000,
        "stream": True,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
        "thinking": {
            "type": "adaptive",
            "display": "summarized",
            "block_binding": {"prefix_mismatch_behavior": "drop_block"},
        },
        "output_config": {"effort": "medium"},
    }
