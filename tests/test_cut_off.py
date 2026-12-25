"""A tool call whose arguments were cut off by the server says so to the model (#39)."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fake_server import (
    Barrier,
    FakeServer,
    anthropic_reply,
    anthropic_tools,
    openai_call,
    openai_reply,
    openai_tools,
    responses_call,
    responses_message,
    responses_reply,
)
from test_cli import run
from test_interactive import opened
from test_sessions import read
from test_tools import call, text

from ppi import create_agent_session

MARKER = "data: [DO" + "NE]"
"""Built here, so that no stream of a test carries it whole."""

INCOMPLETE = "The call arrived incomplete"
"""How the error for the model starts."""

WHOLE = json.dumps({"path": "made.txt", "content": f"echo '{MARKER}'"})
CUT = WHOLE[: WHOLE.index(MARKER[:8])]
"""The arguments, and the same ones where the server cut them: inside the string."""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return (tmp_path / "project").resolve()


@pytest.fixture
def settings(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    """Two OpenAI-compatible providers, one on each API, at the fake server."""
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-key")
    providers = {name: {"baseUrl": f"{server.url}/v1"} for name in ("local", "openai")}
    folder = tmp_path / "home" / ".ppi"
    folder.mkdir()
    found: dict[str, Any] = {"providers": providers}
    (folder / "settings.json").write_text(json.dumps(found), encoding="utf-8")
    return found


async def test_cut_off_call_says_so_to_the_model(
    server: FakeServer, project: Path
) -> None:
    (result,) = await call(server, ("write", CUT))
    assert result["isError"]
    assert text(result).startswith(f'Tool call "write" was not executed. {INCOMPLETE}')
    assert "quotes are not the cause" in text(result)
    assert f"that arrived are:\n{CUT[-80:]}\n\nSend a smaller call" in text(result)
    # The model would repeat the text itself, and be cut off again.
    assert '"data: [DO" and "NE]"' in text(result)
    assert MARKER not in text(result)
    assert "Received arguments:\n" + CUT in text(result)
    assert "Unterminated string" not in text(result)
    assert "Invalid arguments" not in text(result)
    assert not (project / "made.txt").exists()
    # The next request carries the result.
    (block,) = server.requests[1].body["messages"][-1]["content"]
    assert (block["content"], block["is_error"]) == (text(result), True)


@pytest.mark.parametrize(
    "sent",
    [
        '{"path": "made.txt", "content": "echo ',  # inside a string
        '{"path": "made.txt", "content":',  # after a colon
        '{"path": "made.txt",',  # after a comma
        '{"path": "made.txt", "content": "x"',  # before the closing brace
        '{"path": "made.txt", "n": 12',  # inside a number
        '{"path": "made.txt", "b": tru',  # inside a literal
    ],
    ids=["string", "colon", "comma", "brace", "number", "literal"],
)
async def test_every_place_a_call_can_be_cut_off_is_named(
    server: FakeServer, project: Path, sent: str
) -> None:
    (result,) = await call(server, ("write", sent))
    assert result["isError"]
    assert text(result).startswith(f'Tool call "write" was not executed. {INCOMPLETE}')
    assert "Invalid arguments" not in text(result)
    assert not (project / "made.txt").exists()


@pytest.mark.parametrize(
    "sent",
    [
        '{"path": x}',  # a value that is not JSON
        "{'path': 'a'}",  # single quotes
        '{"path": "a",}',  # a trailing comma
        '{"path": "a"}}',  # one brace too many
        '{"path": "a" "content": "b"}',  # no comma
        '{"path": "say "hi" there"}',  # a stray quote
        '["notes.txt"]',  # not an object
        '{"path": "a", "offset": 1e999}',  # not a finite number
        '{"path": "a", "b": True}',  # the literal is not JSON's
        '{"path": "a", "b": tRu}',  # neither is this
        '{"path": "a", "b": tru x}',  # a literal with text after it
        '{"path": "a", "b": NaN}',  # Python reads it, JSON does not
        '{"path": "a", "b": .5}',  # not a number
        '{"path": "a", "b": 01}',  # a leading zero
    ],
    ids=[
        "value",
        "single",
        "trailing",
        "extra",
        "comma",
        "stray",
        "array",
        "number",
        "True",
        "tRu",
        "tru x",
        "NaN",
        "dot",
        "zero",
    ],
)
async def test_wrong_json_keeps_its_message(
    server: FakeServer, project: Path, sent: str
) -> None:
    (result,) = await call(server, ("write", sent))
    assert result["isError"]
    assert text(result).startswith('Invalid arguments for tool "write": ')
    assert "Received arguments:\n" + sent in text(result)
    assert INCOMPLETE not in text(result)
    assert not (project / "made.txt").exists()


async def test_complete_call_with_the_text_runs_and_it_arrives_unchanged(
    server: FakeServer, project: Path
) -> None:
    (result,) = await call(server, ("write", json.loads(WHOLE)))
    assert not result["isError"]
    assert (project / "made.txt").read_text(encoding="utf-8") == f"echo '{MARKER}'"


async def test_reply_cut_off_by_the_length_limit_is_treated_as_before(
    server: FakeServer, project: Path
) -> None:
    server.reply(
        *anthropic_tools(
            ("write", '{"path": "made.txt", "content": "echo '),
            stop_reason="max_tokens",
        )
    )
    server.reply(*anthropic_reply("Sorry"))
    async with await create_agent_session(persist=False) as session:
        await session.prompt("Go")
        (result,) = [m for m in session.messages if m["role"] == "toolResult"]
    assert result["isError"]
    assert "output token limit" in text(result)
    assert INCOMPLETE not in text(result)
    assert not (project / "made.txt").exists()


@pytest.mark.parametrize(
    ("model", "answer", "done"),
    [
        (
            "local/local-1",
            lambda arguments: openai_tools(
                [openai_call("write", arguments[:20], index=0)],
                [openai_call(arguments=arguments[20:], index=0)],
            ),
            lambda: openai_reply("Done"),
        ),
        (
            "openai/gpt-6-luna",
            lambda arguments: responses_reply(
                responses_call("item_1", "call_1", "write", arguments)
            ),
            lambda: responses_reply(responses_message("msg_1", "Done")),
        ),
    ],
    ids=["chat", "responses"],
)
async def test_both_openai_apis_name_a_cut_off_call(
    server: FakeServer,
    project: Path,
    settings: dict[str, Any],
    model: str,
    answer: Callable[[str], list[str | Barrier]],
    done: Callable[[], list[str | Barrier]],
) -> None:
    server.reply(*answer(CUT))
    server.reply(*done())
    async with await create_agent_session(
        model=model, settings=settings, persist=False
    ) as session:
        await session.prompt("Go")
        assert session.last_assistant_text == "Done"
        (result,) = [m for m in session.messages if m["role"] == "toolResult"]
    assert result["isError"]
    assert text(result).startswith(f'Tool call "write" was not executed. {INCOMPLETE}')
    assert not (project / "made.txt").exists()
    # The next request carries the result, as the output of the call or as the
    # content of the message of the tool.
    assert text(result) in strings(server.requests[1].body)


def strings(value: object) -> list[str]:
    """Every string in a request body, at any depth."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in strings(item)]
    if isinstance(value, list):
        return [text for item in value for text in strings(item)]
    return []


def test_command_writes_it_to_the_session_and_the_next_request(
    server: FakeServer, tmp_path: Path
) -> None:
    server.reply(*anthropic_tools(("write", CUT)))
    server.reply(*anthropic_reply("Done"))
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n")
    assert not (tmp_path / "project" / "made.txt").exists()
    (path,) = (tmp_path / "home" / ".ppi" / "sessions").rglob("*.jsonl")
    (tool,) = [
        entry["message"]
        for entry in read(path)
        if (entry.get("message") or {}).get("role") == "toolResult"
    ]
    assert tool["isError"]
    written = tool["content"][0]["text"]
    assert written.startswith(f'Tool call "write" was not executed. {INCOMPLETE}')
    (block,) = server.requests[1].body["messages"][-1]["content"]
    assert block == {
        "type": "tool_result",
        "tool_use_id": "toolu_0",
        "content": written,
        "is_error": True,
    }


def test_conversation_shows_the_call_as_cut_off_and_goes_on(
    server: FakeServer, tmp_path: Path
) -> None:
    server.reply(*anthropic_tools(("write", CUT)))
    server.reply(*anthropic_reply("Done"))
    with opened() as window:
        window.send("Go")
        # The text of the result is drawn after its line, so not yet with "✗ write".
        shown = window.wait("Done")
        assert "✗ write" in shown
        assert "Send a smaller call" in shown
        assert "eived arguments:" in shown
        assert "echo '" in shown
        assert "Invalid arguments" not in shown
        assert "Unterminated string" not in shown
    assert not (tmp_path / "project" / "made.txt").exists()
