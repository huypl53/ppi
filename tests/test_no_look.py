"""The tool `look` is gone (#83): a sub-agent is the one way to have another model read images.

A preset or an agent file with `imageModel: provider/model` is refused, by name, and no
request goes out. No request has a tool `look`, whatever the mode. Sessions of 0.3.0
with calls of `look` can still be continued, shown and forked.
"""

import base64
import json
import re
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, openai_call, openai_reply, openai_tools
from test_builtin import put
from test_cli import PPI, run
from test_image_model import JPEG, ON, PNG, URL
from test_resume import USAGE, answer, text, user
from test_sessions import read_all

from ppi import create_agent_session

PRESETS = "builtin:presets"
AGENT = "name: eyes\ndescription: Reads an image.\nmodel: local/blind\ntools: read"
FIX = 'describe an agent with "model: local/eyes" and "imageModel: main"'


def settings(server: FakeServer, separate: bool = True) -> dict[str, Any]:
    """Presets as 0.3.0 allowed them: with `separate`, one with a separate image model."""
    given = json.loads(json.dumps(ON).replace("SERVER", f"{server.url}/v1"))
    given["presets"]["split"] = {
        "model": "local/plain",
        "thinking": "low",
        **({"imageModel": "local/eyes"} if separate else {}),
    }
    return given


def write(given: dict[str, Any]) -> Path:
    return put(Path.home() / ".ppi" / "settings.json", given)


def agent(head: str) -> Path:
    return put(Path.home() / ".ppi" / "agents" / "eyes.md", f"---\n{head}\n---\nSee.\n")


def declared(server: FakeServer) -> list[list[str]]:
    return [
        [tool["function"]["name"] for tool in r.body.get("tools") or []]
        for r in server.requests
    ]


def newest() -> Path:
    files = sorted(
        (Path.home() / ".ppi" / "sessions").glob("*/*.jsonl"),
        key=lambda path: path.stat().st_mtime,
    )
    assert files
    return files[-1]


@pytest.fixture
def picture() -> Path:
    Path("dot.png").write_bytes(base64.b64decode(PNG))
    Path("dot.jpeg").write_bytes(base64.b64decode(JPEG))
    return Path("dot.png")


# 1. A preset with a separate image model is refused as any other wrong one is.


def test_a_preset_with_a_separate_image_model_is_refused(
    server: FakeServer, picture: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_KEY", "local-secret")
    given = settings(server)
    write(given)
    for extra in ([], ["--preset", "split"]):
        result = run("-p", "Go", *extra)
        assert (result.returncode, result.stdout) == (1, ""), result.stderr
        error = result.stderr
        assert "builtin:presets" in error and "presets.split" in error
        assert "has the imageModel 'local/eyes'" in error
        assert "remove the key from the preset" in error
        assert FIX in error
        assert "~/.ppi/agents/" in error and ".ppi/agents/" in error
        assert "An agent that reads images" in error
        assert "built-in-extensions.md" in error
        assert "Traceback" not in result.stderr
    assert server.requests == []


def test_the_error_of_a_preset_is_seen_in_the_terminal(
    server: FakeServer, picture: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from test_interactive import started

    monkeypatch.setenv("LOCAL_KEY", "local-secret")
    write(settings(server))
    with started(PPI, columns=120) as window:
        # As with any wrong setting, `ppi` says why and does not start.
        shown = window.wait("presets.split")
        assert "'local/eyes'" in shown and "imageModel" in shown
        assert window.leave() == 1
    assert server.requests == []


def test_a_preset_with_only_main_is_as_before(
    server: FakeServer, picture: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_KEY", "local-secret")
    write(settings(server, separate=False))
    server.reply(*openai_tools([openai_call("read", json.dumps({"path": "dot.png"}))]))
    server.reply(*openai_reply("A dot."))
    result = run("-p", "Go", "--preset", "native")
    assert (result.returncode, result.stdout) == (0, "A dot.\n"), result.stderr
    tools = declared(server)
    assert "read" in tools[0] and all("look" not in t for t in tools)
    assert URL in server.requests[1].raw.decode()
    assert "read gives you an image file" in server.requests[0].raw.decode()


# 2. The same value in an agent file: an error that names the file, and the agent is
#    not offered.


def test_an_agent_file_with_a_separate_image_model_is_an_error(
    server: FakeServer, picture: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_KEY", "local-secret")
    given = settings(server, separate=False)
    given["extensions"].append("builtin:subagent")
    write(given)
    path = agent(f"{AGENT}\nimageModel: local/eyes")
    server.reply(*openai_reply("Hello"))
    result = run("-p", "Hi")
    assert result.returncode == 0, result.stderr
    (line,) = (line for line in result.stderr.splitlines() if "eyes.md" in line)
    assert line.startswith("Could not use ") and f"{path}: " in line
    assert "local/eyes" in line and "imageModel" in line
    assert 'Write that model as "model: local/eyes"' in line
    assert '"imageModel: main"' in line
    [tool] = [
        t
        for t in server.requests[0].body["tools"]
        if t["function"]["name"] == "subagent"
    ]
    assert "- general:" in tool["function"]["description"]
    assert "eyes:" not in tool["function"]["description"]


# 3. No request has a tool `look`, in each mode.


@pytest.mark.parametrize("preset", [None, "native", "plain"])
def test_no_request_has_the_tool_look(
    server: FakeServer,
    picture: Path,
    monkeypatch: pytest.MonkeyPatch,
    preset: str | None,
) -> None:
    monkeypatch.setenv("LOCAL_KEY", "local-secret")
    write(settings(server, separate=False))
    extra = ["--preset", preset] if preset else []
    server.reply(*openai_reply("Hello"))
    result = run("-p", "Go", *extra)
    assert (result.returncode, result.stdout) == (0, "Hello\n"), result.stderr
    server.reply(*openai_reply("More"))
    result = run("-p", "/preset native", "--session", str(newest()))
    assert result.returncode == 0, result.stderr
    result = run("-p", "Go on", "--session", str(newest()))
    assert result.returncode == 0, result.stderr
    assert all("look" not in tools for tools in declared(server))


# 5. A session file made by 0.3.0 with a call of `look` and its usage entry.


@pytest.fixture
def old(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A session as 0.3.0 wrote it, in the directory of the sessions: a `look` call, its
    answer and a usage entry."""
    monkeypatch.setenv("LOCAL_KEY", "local-secret")
    # The settings are repaired: the session alone remembers the preset of 0.3.0.
    write(settings(server, separate=False))
    header = {
        "type": "session",
        "version": 3,
        "id": "abc",
        "cwd": str(Path.cwd()),
        "timestamp": "2026-12-29T10:00:00.000Z",
    }
    entries = [
        {"type": "model_change", "provider": "local", "modelId": "plain"},
        {"type": "thinking_level_change", "thinkingLevel": "low"},
        {
            "type": "custom",
            "customType": "builtin:presets",
            "data": {"preset": "split"},
        },
        user("What is in dot.png?"),
        {
            "type": "message",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "toolCall",
                        "id": "look_1",
                        "name": "look",
                        "arguments": {"path": "dot.png", "question": "What?"},
                    }
                ],
                "api": "openai-completions",
                "provider": "local",
                "model": "plain",
                "usage": USAGE,
                "stopReason": "toolUse",
                "timestamp": 1,
            },
        },
        {
            "type": "message",
            "message": {
                "role": "toolResult",
                "toolCallId": "look_1",
                "toolName": "look",
                "content": [{"type": "text", "text": "[local/eyes]\nA red dot."}],
                "isError": False,
                "timestamp": 1,
            },
        },
        {
            "type": "usage",
            "kind": "look",
            "provider": "local",
            "model": "eyes",
            "usage": USAGE,
        },
        answer(
            text("It is a red dot."),
            api="openai-completions",
            provider="local",
            model="plain",
        ),
    ]
    lines = [header]
    parent = None
    for number, entry in enumerate(entries, 1):
        entry = {"id": f"e{number}", "parentId": parent, **entry}
        parent = entry["id"]
        lines.append(entry)  # type: ignore[arg-type]
    # As ppi names the folder of a project: its path with the slashes as dashes.
    name = re.sub(r"[/\\:]", "-", str(Path.cwd()).lstrip("/"))
    path = (
        Path.home() / ".ppi" / "sessions" / f"--{name}--" / "2026-12-29T10-00-00.jsonl"
    )
    path.parent.mkdir(parents=True)
    path.write_text(
        "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
    )
    return path


def totals(path: Path) -> dict[str, Any]:
    usages = [e for e in read_all(path) if e["type"] == "usage"]
    return {"entries": usages, "count": len(usages)}


def test_an_old_session_with_a_call_of_look_can_be_continued(
    server: FakeServer, old: Path
) -> None:
    before = totals(old)
    assert [(e["kind"], e["usage"]["totalTokens"]) for e in before["entries"]] == [
        ("look", 3)
    ]
    server.reply(*openai_reply("Still red."))
    result = run("-p", "And now?", "-c")
    assert (result.returncode, result.stdout) == (0, "Still red.\n"), result.stderr
    # The conversation still holds the call and its answer, and no tool is `look`.
    sent = server.requests[-1].raw.decode()
    assert '"name":"look"' in sent.replace(" ", "")
    assert "A red dot." in sent
    assert all("look" not in tools for tools in declared(server))
    assert totals(old) == before


def test_an_old_session_is_shown_in_the_terminal_and_in_the_trace(
    server: FakeServer, old: Path
) -> None:
    from test_interactive import started

    with started(PPI, "--session", str(old), columns=120) as window:
        # The Window knows the status line by its provider only for some: read until
        # the screen is complete instead of waiting for it to be called drawn.
        while "9 tokens" not in window.text:
            assert window._read(10)
        shown = window.text
        assert "> What is in dot.png?" in shown
        assert "[local/eyes]" in shown
        assert "It is a red dot." in shown
        assert PNG[:20] not in shown
        window.send("/quit")
        assert window.leave() == 0
    assert server.requests == []


async def test_an_old_session_is_shown_in_the_trace(
    server: FakeServer, old: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_extension_ui import User
    from test_trace import address_of, is_open, trace_of

    ui = User()
    async with await create_agent_session(
        session_file=old,
        settings=settings(server, separate=False),
        extensions=["builtin:trace"],
        ui=ui,
    ) as session:
        address = await address_of(session, ui)
        trace = trace_of(address)
    calls = [
        block
        for event in trace["events"]
        for block in event["blocks"]
        if block["type"] == "toolCall"
    ]
    assert [c["name"] for c in calls] == ["look"]
    assert calls[0]["result"]["content"] == [
        {"type": "text", "text": "[local/eyes]\nA red dot."}
    ]
    # What `look` used is part of the total: three usages of 1 input and 2 output.
    assert (trace["usage"]["input"], trace["usage"]["output"]) == (3, 6)
    assert not is_open(address)


def test_an_old_session_can_be_forked(server: FakeServer, old: Path) -> None:
    from ppi import fork_session

    fork = fork_session(old)
    server.reply(*openai_reply("Again."))
    result = run("-p", "Go", "--session", str(fork))
    assert (result.returncode, result.stdout) == (0, "Again.\n"), result.stderr
    assert "A red dot." in server.requests[-1].raw.decode()
    assert all("look" not in tools for tools in declared(server))
