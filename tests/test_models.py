import asyncio
from typing import Any

import pytest
from fake_server import Barrier, FakeServer, openai_reply

from ppi import AgentEvent, create_agent_session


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
