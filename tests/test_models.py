import asyncio
from typing import Any

import pytest
from fake_server import (
    MESSAGE_START,
    Barrier,
    FakeServer,
    anthropic_block,
    anthropic_reply,
    anthropic_stop,
    anthropic_text,
    openai_chunk,
    openai_reply,
)

from ppi import AgentEvent, AssistantMessage, create_agent_session


@pytest.fixture
def settings(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """One OpenAI-compatible provider, `local`, served by the fake server."""
    monkeypatch.setenv("LOCAL_KEY", "local-secret")
    return {
        "defaultProvider": "local",
        "defaultModel": "local-1",
        "providers": {
            "local": {
                "baseUrl": f"{server.url}/v1/",
                "apiKey": "$LOCAL_KEY",
                "models": [
                    {
                        "id": "local-1",
                        "contextWindow": 32000,
                        "maxTokens": 4000,
                        "cost": {
                            **{"input": 1, "output": 10},
                            **{"cacheRead": 0.1, "cacheWrite": 2},
                        },
                    }
                ],
            }
        },
    }


async def test_openai_compatible_endpoint_streams_an_answer(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    barrier = Barrier()
    server.reply(*openai_reply("Hel", barrier, "lo"))
    server.reply(*openai_reply("Bye"))
    deltas: asyncio.Queue[str] = asyncio.Queue()

    def listener(event: AgentEvent) -> None:
        if event["type"] == "message_update":
            deltas.put_nowait(event["assistantMessageEvent"]["delta"])

    async with await create_agent_session(settings=settings) as session:
        session.subscribe(listener)
        prompt = asyncio.create_task(session.prompt("Hi"))
        assert await asyncio.wait_for(deltas.get(), 5) == "Hel"
        assert not prompt.done()
        barrier.release()
        await prompt
        answer = session.messages[-1]
        await session.prompt("Leave")

    assert answer == {
        "timestamp": answer["timestamp"],
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello"}],
        "api": "openai-completions",
        "provider": "local",
        "model": "local-1",
        "responseId": "chatcmpl-1",
        "usage": {
            "input": 300,
            "output": 200,
            "cacheRead": 600,
            "cacheWrite": 100,
            "totalTokens": 1200,
            "cost": {
                "input": pytest.approx(0.0003),
                "output": pytest.approx(0.002),
                "cacheRead": pytest.approx(0.00006),
                "cacheWrite": pytest.approx(0.0002),
                "total": pytest.approx(0.00256),
            },
        },
        "stopReason": "stop",
    }
    request = server.requests[1]
    assert request.path == "/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer local-secret"
    system, *messages = request.body.pop("messages")
    assert system["role"] == "system"
    assert "<cwd>" in system["content"]
    assert messages == [
        {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": [{"type": "text", "text": "Leave"}]},
    ]
    assert request.body == {
        "model": "local-1",
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": 4000,
    }


async def ask(settings: dict[str, Any], model: str | None = None) -> AssistantMessage:
    async with await create_agent_session(model=model, settings=settings) as session:
        await session.prompt("Hi")
        answer = session.messages[-1]
        assert answer["role"] == "assistant"
        return answer


async def test_endpoint_without_a_key_or_known_limits_gets_neither(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    settings["providers"]["local"] = {"baseUrl": f"{server.url}/v1"}
    server.reply(*openai_reply("Hello"))
    assert (await ask(settings))["stopReason"] == "stop"
    assert "authorization" not in server.requests[0].headers
    assert "max_tokens" not in server.requests[0].body


async def test_openai_itself_is_built_in(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    settings = {"providers": {"openai": {"baseUrl": f"{server.url}/v1"}}}
    server.reply(*openai_reply("Hello"))
    answer = await ask(settings, "gpt-6.2-sol")
    assert (answer["provider"], answer["model"]) == ("openai", "gpt-6.2-sol")
    assert server.requests[0].headers["authorization"] == "Bearer openai-secret"
    assert server.requests[0].body["max_completion_tokens"] == 128000


async def test_reasoning_and_the_model_that_answered_are_recorded(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    server.reply(
        openai_chunk({"role": "assistant", "content": None}, model="local-1-dated"),
        openai_chunk({"reasoning_content": "Let me "}),
        openai_chunk({"reasoning_content": "think"}),
        ": keep-alive\r\n\r\n",
        *openai_reply("Hello", model="local-1-dated"),
    )
    server.reply(*openai_reply("Bye"))
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("Hi")
        answer = session.messages[-1]
        await session.prompt("Leave")
    assert answer["role"] == "assistant"
    assert answer["content"] == [
        {
            "type": "thinking",
            "thinking": "Let me think",
            "thinkingSignature": "reasoning_content",
        },
        {"type": "text", "text": "Hello"},
    ]
    assert answer["model"] == "local-1"
    assert answer.get("responseModel") == "local-1-dated"
    # As in pi, it goes back to the model in the field it came from.
    assert server.requests[1].body["messages"][2] == {
        "role": "assistant",
        "content": "Hello",
        "reasoning_content": "Let me think",
    }


@pytest.mark.parametrize(
    ("status", "parts", "expected"),
    [
        (404, ['{"error":{"message":"No such model"}}'], "error 404: No such model"),
        (400, ['{"error":"Told why"}'], 'error 400: {"error":"Told why"}'),
        (401, ['{"error":{"message":"Bad key local-secret"}}'], "Bad key [API key]"),
        (401, ["x" * 495 + "local-secret"], "error 401: xxx"),
        (200, ['data: {"error":{"message":"Overloaded"}}\n\n'], "error: Overloaded"),
        (200, ['data: {"error":"local-secret"}\n\n'], "error: [API key]"),
        (200, [openai_chunk({"content": "Half"})], "ended before the reply"),
        (200, openai_reply("", finish_reason="content_filter"), "content_filter"),
        (200, openai_reply("", finish_reason="tool_calls"), "tool_calls"),
        (200, ["data: {oops\n\n"], "unexpected response"),
        (200, ["data: []\n\n"], "unexpected response"),
        (200, ['{"choices":[]}'], "ended before the reply"),
    ],
)
async def test_endpoint_failure_ends_as_an_error_message(
    server: FakeServer,
    settings: dict[str, Any],
    status: int,
    parts: list[str],
    expected: str,
) -> None:
    server.reply(*parts, status=status)
    server.reply(*openai_reply("Fine"))
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("Hi")
        answer = session.messages[-1]
        assert answer["role"] == "assistant"
        assert answer["stopReason"] == "error"
        assert expected in answer.get("errorMessage", "")
        await session.prompt("Retry")
        assert session.last_assistant_text == "Fine"
        assert session.session_file
        saved = session.session_file.read_text(encoding="utf-8")
    assert "local-" + "s" not in saved
    roles = [message["role"] for message in server.requests[1].body["messages"]]
    assert roles == ["system", "user", "user"]


async def test_anthropic_key_is_not_quoted_from_an_error(server: FakeServer) -> None:
    server.reply('{"error":{"message":"invalid dummy-key"}}', status=401)
    assert (await ask({})).get("errorMessage", "").endswith("invalid [API key]")


async def test_unreachable_endpoint_is_named(settings: dict[str, Any]) -> None:
    settings["providers"]["local"]["baseUrl"] = "http://127.0.0.1:1/v1"
    error = (await ask(settings)).get("errorMessage", "")
    assert "The request to local failed" in error
    assert "http://127.0.0.1:1/v1" in error
