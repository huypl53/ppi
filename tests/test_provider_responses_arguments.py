"""A tool call of the Responses API whose arguments are an object (#50)."""

import json
from typing import Any

import pytest
from fake_server import FakeServer, responses_message, responses_reply, sse
from test_cli import run
from test_sessions import read

from ppi import create_agent_session

ITEM: dict[str, Any] = {
    "type": "function_call",
    "id": "fc_0",
    "call_id": "call_0",
    "name": "bash",
    "arguments": {"command": "echo a > a.txt"},
    "status": "completed",
}


def reply() -> list[str]:
    """A complete reply, as the fake server would send it, with `arguments` as an object.

    Some servers that are compatible with the API send the object instead of its JSON
    text. The chat completions parser of ppi accepts that.
    """
    return [
        sse(
            {
                "type": "response.created",
                "response": {"id": "resp_1", "status": "in_progress", "usage": None},
            }
        ),
        sse({"type": "response.output_item.added", "output_index": 0, "item": ITEM}),
        sse({"type": "response.output_item.done", "output_index": 0, "item": ITEM}),
        sse(
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "status": "completed",
                    "output": [],
                    "usage": {
                        "input_tokens": 100,
                        "output_tokens": 10,
                        "total_tokens": 110,
                    },
                },
            }
        ),
    ]


@pytest.fixture
def settings(
    server: FakeServer, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-key")
    return {"providers": {"openai": {"baseUrl": f"{server.url}/v1"}}}


async def test_call_with_arguments_as_an_object_runs(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    server.reply(*reply())
    server.reply(*responses_reply(responses_message("msg_9", "Done")))
    async with await create_agent_session(
        model="openai/gpt-6-luna", settings=settings
    ) as session:
        await session.prompt("Go")
        answer = session.messages[2]
        assert answer["role"] == "assistant"
        assert answer["stopReason"] == "toolUse"
        (call,) = [b for b in answer["content"] if b["type"] == "toolCall"]
        assert call["arguments"] == {"command": "echo a > a.txt"}
        assert len(server.requests) == 2


def test_command_does_not_print_a_traceback(
    server: FakeServer, settings: dict[str, Any], tmp_path: Any
) -> None:
    path = tmp_path / "home" / ".ppi" / "settings.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(settings), encoding="utf-8")
    server.reply(*reply())
    server.reply(*responses_reply(responses_message("msg_9", "Done")))
    result = run("--model", "openai/gpt-6-luna", "-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n")
    assert "Traceback" not in result.stderr
    (file,) = (tmp_path / "home" / ".ppi" / "sessions").glob("*/*.jsonl")
    kinds = [
        entry["message"].get("stopReason", entry["message"]["role"])
        for entry in read(file)[4:]
        if entry["type"] == "message"
    ]
    assert kinds == ["user", "toolUse", "toolResult", "stop"]
