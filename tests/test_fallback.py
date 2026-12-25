"""The built-in extension `fallback`: go on with another model when one keeps failing."""

import json
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, openai_call, openai_reply, openai_tools
from test_builtin import put
from test_cli import run
from test_sessions import read

NAME = "builtin:fallback"
FIRST, SECOND = "first", "second"
OVERLOADED = json.dumps({"error": {"message": "Overloaded"}})
EDIT = {"path": "made.txt", "content": "from the second model\n"}
ON = {"extensions": [NAME], "fallbackModels": [FIRST, SECOND]}


@pytest.fixture
def settings(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("LOCAL_KEY", "local-secret")
    return {
        "defaultProvider": "local",
        "defaultModel": FIRST,
        "providers": {
            "local": {
                "baseUrl": f"{server.url}/v1",
                "apiKey": "$LOCAL_KEY",
                "models": [{"id": FIRST}, {"id": SECOND}],
            }
        },
    }


def saved() -> Path:
    (path,) = (Path.home() / ".ppi" / "sessions").glob("*/*.jsonl")
    return path


def outline(path: Path) -> list[str]:
    """The entries that matter, as "type" or "message:stopReason"."""
    found = []
    for entry in read(path):
        if entry["type"] == "message":
            role = entry["message"]["role"]
            if role == "assistant":
                reason = entry["message"]["stopReason"]
                found.append(f"{role}:{entry['message']['model']}:{reason}")
            elif role == "toolResult":
                found.append("toolResult")
        elif entry["type"] == "model_change":
            found.append(f"model_change:{entry['modelId']}")
    return found


def writing(server: FakeServer) -> None:
    """Let the model write the file, then answer."""
    server.reply(*openai_tools([openai_call("write", json.dumps(EDIT))]))
    server.reply(*openai_reply("Done by the second"))


def test_second_model_goes_on_with_the_work(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    put(Path.home() / ".ppi" / "settings.json", settings | ON)
    for _ in range(4):
        server.reply(OVERLOADED, status=529)
    writing(server)
    result = run("-p", "Write made.txt")
    assert (result.returncode, result.stdout) == (0, "Done by the second\n"), (
        result.stderr
    )
    assert Path("made.txt").read_text("utf-8") == "from the second model\n"
    found = outline(saved())
    assert found == [
        f"model_change:{FIRST}",
        *[f"assistant:{FIRST}:error"] * 4,
        f"model_change:{SECOND}",
        f"assistant:{SECOND}:toolUse",
        "toolResult",
        f"assistant:{SECOND}:stop",
    ]
    assert [request.body["model"] for request in server.requests] == [FIRST] * 4 + [
        SECOND
    ] * 2
