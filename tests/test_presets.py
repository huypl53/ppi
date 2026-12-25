"""`builtin:presets` switches the model and the thinking level together."""

import json
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, anthropic_reply, openai_reply
from test_cli import run
from test_sessions import read_all

ON = {
    "extensions": ["builtin:presets"],
    "defaultProvider": "local",
    "defaultModel": "plain",
    "providers": {
        "local": {"baseUrl": "SERVER", "apiKey": "$LOCAL_KEY"},
        "other": {"baseUrl": "SERVER", "apiKey": "$OTHER_KEY"},
    },
    "presets": {
        "cheap": {"model": "local/flash", "thinking": "low"},
        "strong": {"model": "other/mighty", "thinking": "high"},
    },
}


@pytest.fixture
def settings(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("LOCAL_KEY", "local-secret")
    monkeypatch.setenv("OTHER_KEY", "other-secret")
    given = json.loads(json.dumps(ON).replace("SERVER", f"{server.url}/v1"))
    path = Path.home() / ".ppi" / "settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(given), encoding="utf-8")
    return given


def requests(server: FakeServer) -> list[tuple[str | None, Any, Any]]:
    """The model, the thinking level and the key of each request."""
    found = []
    for request in server.requests:
        body = request.body
        level = (body.get("output_config") or {}).get("effort") or body.get(
            "reasoning_effort"
        )
        key = request.headers.get("authorization") or request.headers.get("x-api-key")
        found.append((body.get("model"), level, key))
    return found


def test_the_real_ppi_starts_with_a_preset(server: FakeServer, settings: dict) -> None:
    server.reply(*openai_reply("Hello"))
    result = run("--preset", "cheap", "-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Hello\n"), result.stderr
    assert requests(server) == [("flash", "low", "Bearer local-secret")]
    [path] = (Path.home() / ".ppi" / "sessions").glob("*/*.jsonl")
    entries = read_all(path)
    changes = [
        (entry["type"], entry.get("modelId") or entry.get("thinkingLevel"))
        for entry in entries
        if entry["type"] in ("model_change", "thinking_level_change")
    ]
    # The session starts with its default, and the preset switches before any message.
    assert changes[-2:] == [("model_change", "flash"), ("thinking_level_change", "low")]
    first_message = next(i for i, e in enumerate(entries) if e["type"] == "message")
    assert all(e["type"] != "message" for e in entries[: first_message - 1])
    assert [
        e["data"]["kind"] for e in entries[:first_message] if e.get("customType")
    ] == [
        "extensions_loaded",
        "model_changed",
        "thinking_level_changed",
    ]


def test_off_by_default(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))
    result = run("-p", "Hi", "--preset", "cheap")
    assert result.returncode == 2
    assert server.requests == []


def session() -> Path:
    [path] = (Path.home() / ".ppi" / "sessions").glob("*/*.jsonl")
    return path


def test_the_command_switches_before_the_next_request(
    server: FakeServer, settings: dict
) -> None:
    server.reply(*openai_reply("One"))
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "One\n"), result.stderr
    path = session()
    result = run("-p", "/preset strong", "--session", str(path))
    assert result.returncode == 0, result.stderr
    assert len(server.requests) == 1
    server.reply(*openai_reply("Three"))
    result = run("-p", "Again", "--session", str(path))
    assert (result.returncode, result.stdout) == (0, "Three\n"), result.stderr
    assert requests(server) == [
        ("plain", None, "Bearer local-secret"),
        ("mighty", "high", "Bearer other-secret"),
    ]
    changes = [
        (e["type"], e.get("modelId") or e.get("thinkingLevel"))
        for e in read_all(path)
        if e["type"] in ("model_change", "thinking_level_change")
    ]
    assert changes == [
        ("model_change", "plain"),
        ("thinking_level_change", "off"),
        ("model_change", "mighty"),
        ("thinking_level_change", "high"),
    ]
    # The audit names the extension right before each change, as everywhere.
    who = {"extension": "builtin:presets", "command": "preset"}
    entries = read_all(path)
    for kind, change in (
        ("model_changed", ("model_change", "mighty")),
        ("thinking_level_changed", ("thinking_level_change", "high")),
    ):
        (at,) = [
            i for i, e in enumerate(entries) if e.get("data", {}).get("kind") == kind
        ]
        assert entries[at]["data"] == {"kind": kind, **who}
        got = entries[at + 1]
        assert (got["type"], got.get("modelId") or got.get("thinkingLevel")) == change


def test_an_unknown_name_lists_the_ones_that_exist_and_changes_nothing(
    server: FakeServer, settings: dict
) -> None:
    server.reply(*openai_reply("One"))
    result = run("-p", "/preset nonsense")
    assert result.returncode == 1
    assert result.stdout == ""
    assert (
        'The preset "nonsense" is not in the settings. Choose from: cheap, strong.'
        in (result.stderr)
    )
    assert server.requests == []
    assert list((Path.home() / ".ppi" / "sessions").glob("*/*.jsonl")) == []


def test_without_a_name_it_lists_them_and_marks_the_one_in_use(
    server: FakeServer, settings: dict
) -> None:
    server.reply(*openai_reply("One"))
    result = run("-p", "Hi", "--preset", "cheap")
    assert result.returncode == 0, result.stderr
    path = session()
    result = run("-p", "/preset", "--session", str(path))
    assert result.returncode == 0, result.stderr
    assert "* cheap: local/flash, thinking low" in result.stderr
    assert "  strong: other/mighty, thinking high" in result.stderr
    assert len(server.requests) == 1
