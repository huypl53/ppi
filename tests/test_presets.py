"""`builtin:presets` switches the model and the thinking level together."""

import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, anthropic_reply, openai_reply
from test_cli import PPI, run
from test_extension_ui import User
from test_sessions import read_all

from ppi import create_agent_session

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


def test_a_preset_with_an_unknown_model_is_an_error_at_the_start(
    server: FakeServer, settings: dict
) -> None:
    settings["presets"]["broken"] = {"model": "nowhere/nothing", "thinking": "low"}
    write(settings)
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert 'The preset "broken" cannot be used' in result.stderr
    assert "nowhere/nothing" in result.stderr
    assert server.requests == []


def test_a_preset_with_an_unknown_level_is_an_error_at_the_start(
    server: FakeServer, settings: dict
) -> None:
    settings["presets"]["broken"] = {"model": "local/flash", "thinking": "extreme"}
    write(settings)
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert "presets.broken" in result.stderr
    assert "'extreme'" in result.stderr
    assert "off, minimal, low" in result.stderr
    assert server.requests == []


def write(settings: dict) -> None:
    path = Path.home() / ".ppi" / "settings.json"
    path.write_text(json.dumps(settings), encoding="utf-8")


def test_a_preset_that_cannot_be_used_sends_no_request(
    server: FakeServer, settings: dict
) -> None:
    """As with an extension that does not load, nothing goes to the model."""
    settings["presets"]["broken"] = {"model": "nowhere/nothing", "thinking": "low"}
    write(settings)
    for extra in ([], ["--preset", "broken"]):
        result = run("-p", "Hi", *extra)
        assert (result.returncode, result.stdout) == (1, ""), result.stderr
        assert 'The preset "broken" cannot be used' in result.stderr
        assert "nowhere/nothing" in result.stderr
    assert server.requests == []
    # Each run has its own session, and each ends with an answer that was aborted.
    for path in (Path.home() / ".ppi" / "sessions").glob("*/*.jsonl"):
        answers = [e["message"] for e in read_all(path) if e["type"] == "message"]
        assert [m["role"] for m in answers] == ["system", "user", "assistant"]
        assert answers[-1]["stopReason"] == "aborted"


def test_after_the_settings_are_repaired_the_preset_is_used(
    server: FakeServer, settings: dict
) -> None:
    settings["presets"]["cheap"]["model"] = "nowhere/flash"
    write(settings)
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert 'The preset "cheap" cannot be used' in result.stderr
    path = session()
    settings["presets"]["cheap"]["model"] = "local/flash"
    write(settings)
    server.reply(*openai_reply("Hello"))
    result = run("-p", "Again", "--preset", "cheap", "--session", str(path))
    assert (result.returncode, result.stdout) == (0, "Hello\n"), result.stderr
    assert requests(server) == [("flash", "low", "Bearer local-secret")]
    assert "The preset" not in result.stderr


def test_in_a_conversation_the_command_switches_for_the_next_message(
    server: FakeServer, settings: dict, tmp_path: Path
) -> None:
    from test_interactive import started

    server.reply(*openai_reply("One"))
    server.reply(*openai_reply("Two"))
    with started(PPI, columns=120) as window:

        def shown(wanted: str | Callable[[str], bool], *, busy: bool = True) -> str:
            """The screen once it shows the text, or `wanted` holds for it.

            `Window.wait` only ends on a status line of a built-in model, and these are
            of other providers.
            """

            def is_there() -> bool:
                text = window.text
                is_shown = (
                    wanted(text) if not isinstance(wanted, str) else wanted in text
                )
                return is_shown and (busy or "Ctrl-C to" not in text)

            limit = time.monotonic() + 10
            while not is_there():
                if time.monotonic() > limit or not window._read(
                    max(0.1, limit - time.monotonic())
                ):
                    raise AssertionError(f"{wanted!r} did not appear:\n{window.text}")
            return window.text

        def shown_idle_with_model(model: str) -> str:
            """The screen once it is idle and its status line names the model."""
            return shown(
                lambda text: text.rpartition("\n")[2].startswith(model), busy=False
            )

        # Not only the name: the warning about its prices comes before the prompt is ready.
        shown_idle_with_model("local/plain")
        window.send("Hi")
        shown("One", busy=False)
        window.send("/preset strong")
        text = shown("Now using strong: other/mighty, thinking high.", busy=False)
        # Once the screen is drawn again, the status line names the model of the preset.
        text = shown_idle_with_model("other/mighty")
        assert text.rpartition("\n")[2].startswith("other/mighty")
        window.send("/preset")
        text = shown("* strong: other/mighty, thinking high", busy=False)
        # The one in use is marked, and the other one is not.
        assert "Presets. * marks the one in use." in text
        assert re.search(r"^\s{2}cheap: local/flash, thinking low$", text, re.MULTILINE)
        assert not re.search(r"^\s+\* cheap", text, re.MULTILINE)
        window.send("And now")
        shown("Two", busy=False)
        window.send("/quit")
        assert window.leave() == 0
    assert requests(server) == [
        ("plain", None, "Bearer local-secret"),
        ("mighty", "high", "Bearer other-secret"),
    ]
    [path] = (tmp_path / "home").rglob("*.jsonl")
    changes = [
        (e["type"], e.get("modelId") or e.get("thinkingLevel"))
        for e in read_all(path)
        if e["type"] in ("model_change", "thinking_level_change")
    ]
    assert changes[-2:] == [
        ("model_change", "mighty"),
        ("thinking_level_change", "high"),
    ]


def test_a_preset_whose_key_is_missing_names_it_and_sends_no_request(
    server: FakeServer, settings: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OTHER_KEY")
    server.reply(*openai_reply("Hello"))
    result = run("-p", "Hi", "--preset", "strong")
    assert (result.returncode, result.stdout) == (1, ""), result.stderr
    assert (
        'The preset "strong" cannot be used: No API key found for other. Set the '
        "OTHER_KEY environment variable."
    ) in result.stderr
    assert server.requests == []


async def test_a_level_that_the_model_lacks_is_said_and_the_preset_is_marked() -> None:
    ui = User()
    name = "anthropic/claude-opus-5-6"
    settings = {"presets": {"low": {"model": name, "thinking": "minimal"}}}
    async with await create_agent_session(
        extensions=["builtin:presets"], settings=settings, ui=ui
    ) as session:
        await session.prompt("/preset low")
        level = session.thinking_level
        assert level != "minimal"
        said = f"Now using low: {name}, thinking {level}. The model does not have"
        assert said in ui.seen[-1][1]
        await session.prompt("/preset")
        assert "* low: " in ui.seen[-1][1]


async def test_without_presets_the_list_says_how_to_add_one() -> None:
    ui = User()
    async with await create_agent_session(
        extensions=["builtin:presets"], ui=ui
    ) as session:
        await session.prompt("/preset")
    assert "There is no preset." in ui.seen[-1][1]
