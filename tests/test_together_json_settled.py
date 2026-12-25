"""Together: `--mode json` and what `background` and `subagent` save at the end (#42).

A job or a sub-agent that still runs when the answer is done is stopped at the end of the
session, and the model is told in a message. In JSON mode that message comes as two
events after `agent_settled`.
"""

import json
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
)
from test_builtin import put
from test_cli import run

BOTH = ["builtin:background", "builtin:subagent"]
"""Off until the settings turn them on."""
TASK = "Look"
"""What the sub-agent is asked, and so the first message of its session."""
NORMAL = "coding assistant"
"""The start of the system prompt, the first message of a request to `local`."""


@pytest.fixture(autouse=True)
def key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_KEY", "local-secret")


def settings(
    server: FakeServer, extensions: list[str], anthropic: bool = False
) -> None:
    """The default model is `local/first`, or a built-in one of Anthropic.

    The sub-agent needs the API of Anthropic: there the server can tell its requests from
    those of the conversation, because the system prompt is not one of the messages. With
    the other API every request begins with the system prompt, which says the same in a
    sub-agent.
    """
    given: dict[str, Any] = {"extensions": extensions}
    if anthropic:
        given |= {"defaultProvider": "anthropic", "defaultModel": "claude-opus-5-6"}
    else:
        given |= {
            "defaultProvider": "local",
            "defaultModel": "first",
            "providers": {
                "local": {
                    "baseUrl": f"{server.url}/v1",
                    "apiKey": "$LOCAL_KEY",
                    "models": [{"id": "first"}],
                }
            },
        }
    put(Path.home() / ".ppi" / "settings.json", given)


def job(server: FakeServer) -> None:
    """The model starts a job, and says so. The job outlives the answer."""
    call = openai_call("bash", json.dumps({"command": "sleep 30", "background": True}))
    server.reply(*openai_tools([call]), to=NORMAL)
    server.reply(*openai_reply("Started"), to=NORMAL)


def hand_over(server: FakeServer) -> None:
    """The model hands a task to a sub-agent in the background, and says so.

    The sub-agent waits for its answer, so it still runs when the session ends.
    """
    call: tuple[str, dict[str, Any]] = (
        "subagent",
        {"agent": "general", "task": TASK, "background": True},
    )
    server.reply(*anthropic_tools(call), to="Start")
    server.reply(*anthropic_reply("Started"), to="Start")
    server.reply(*anthropic_reply(Barrier(), "SUB-ANSWER"), to=TASK)


CASES = [(job, False), (hand_over, True)]


def events(result: Any) -> list[dict[str, Any]]:
    return [json.loads(line) for line in result.stdout.splitlines()]


def kinds(result: Any) -> list[str]:
    """The events, with the role of each message."""
    found = []
    for event in events(result):
        kind = event["type"]
        if kind in ("message_start", "message_end"):
            kind += f":{event['message']['role']}"
        found.append(kind)
    return found


def last_line() -> str:
    (path,) = (Path.home() / ".ppi" / "sessions").glob("*/*.jsonl")
    return path.read_text("utf-8").splitlines()[-1]


@pytest.mark.parametrize(("start", "anthropic"), CASES, ids=["job", "sub-agent"])
def test_only_the_message_of_the_end_follows_agent_settled(
    server: FakeServer, start: Any, anthropic: bool
) -> None:
    settings(server, BOTH, anthropic)
    start(server)
    result = run("--mode", "json", "-p", "Start")

    assert (result.returncode, events(result)[0]["type"]) == (0, "session"), (
        result.stderr
    )
    assert "was stopped, because the session ended" in result.stderr
    seen = kinds(result)
    (place,) = [index for index, kind in enumerate(seen) if kind == "agent_settled"]
    assert seen[place + 1 :] == ["message_start:custom", "message_end:custom"]


@pytest.mark.parametrize(("start", "anthropic"), CASES, ids=["job", "sub-agent"])
def test_the_session_ends_with_the_message(
    server: FakeServer, start: Any, anthropic: bool
) -> None:
    """What the other test sees after `agent_settled` is the last entry of the session.

    So it is the message that the guide of `background` promises for the next model.
    """
    settings(server, BOTH, anthropic)
    start(server)
    result = run("-p", "Start")

    assert (result.returncode, result.stdout) == (0, "Started\n"), result.stderr
    assert "was stopped, because the session ended" in result.stderr
    assert last_line().startswith('{"type":"custom_message"')
    assert "was stopped, because the session ended" in last_line()


def test_a_plain_answer_ends_with_agent_settled(server: FakeServer) -> None:
    """Without anything that runs in the background, the last event is `agent_settled`."""
    settings(server, BOTH)
    server.reply(*openai_reply("Plain"), to=NORMAL)
    result = run("--mode", "json", "-p", "Start")

    assert (result.returncode, kinds(result)[-1]) == (0, "agent_settled"), result.stderr
