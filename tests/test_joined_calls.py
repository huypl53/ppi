"""Some servers of the chat completions API join parallel tool calls into one."""

import json
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, openai_call, openai_reply, openai_tools
from test_cli import run

from ppi import (
    ExtensionAPI,
    ExtensionContext,
    ToolCallDecision,
    ToolCallEvent,
    create_agent_session,
)


def bash(command: str) -> str:
    return json.dumps({"command": command})


# Appending shows how often each one ran.
ONE = bash("echo one >> one.txt")
TWO = bash("echo two >> two.txt")
BOTH = {"one.txt": "one\n", "two.txt": "two\n"}


def files() -> dict[str, str]:
    return {path.name: path.read_text(encoding="utf-8") for path in Path().iterdir()}


@pytest.fixture
def settings(server: FakeServer, tmp_path: Path) -> dict[str, Any]:
    found = {"providers": {"local": {"baseUrl": f"{server.url}/v1"}}}
    folder = tmp_path / "home" / ".ppi"
    folder.mkdir()
    (folder / "settings.json").write_text(json.dumps(found), encoding="utf-8")
    return found


def test_command_runs_both(
    server: FakeServer, settings: dict[str, Any], tmp_path: Path
) -> None:
    server.reply(*openai_tools([openai_call("bash", ONE + TWO, index=0, id="call_1")]))
    server.reply(*openai_reply("Done"))
    result = run("--model", "local/local-1", "-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n")
    assert files() == BOTH

    (session,) = (tmp_path / "home" / ".ppi" / "sessions").rglob("*.jsonl")
    messages = [
        entry["message"]
        for line in session.read_text(encoding="utf-8").splitlines()
        if (entry := json.loads(line))["type"] == "message"
    ]
    (calls,) = [
        message["content"]
        for message in messages
        if message.get("stopReason") == "toolUse"
    ]
    assert [(call["name"], call["arguments"]) for call in calls] == [
        ("bash", json.loads(ONE)),
        ("bash", json.loads(TWO)),
    ]
    ids = [call["id"] for call in calls]
    assert ids[0] == "call_1"
    assert ids[1] not in ("", "call_1")
    results = [message for message in messages if message["role"] == "toolResult"]
    assert [(r["toolCallId"], r["isError"]) for r in results] == [
        (id_, False) for id_ in ids
    ]

    answer, *sent = server.requests[1].body["messages"][-3:]
    assert [
        (call["id"], json.loads(call["function"]["arguments"]))
        for call in answer["tool_calls"]
    ] == list(zip(ids, [json.loads(ONE), json.loads(TWO)], strict=True))
    assert [message["tool_call_id"] for message in sent] == ids


@pytest.mark.parametrize(
    ("arguments", "expected", "errors"),
    [
        pytest.param(f" {ONE}\n{TWO} ", BOTH, [False, False], id="space between"),
        pytest.param(ONE + TWO + ONE, BOTH, [False, False], id="repeated later"),
        pytest.param(ONE + ONE, {"one.txt": "one\n"}, [False], id="equal"),
        pytest.param(
            '{"wrong": 1}' + TWO,
            {"two.txt": "two\n"},
            [True, False],
            id="one does not fit",
        ),
        pytest.param('{"a": 1}{"a": true}', {}, [True, True], id="equal in Python"),
        pytest.param(
            bash("echo '}{' >> one.txt"),
            {"one.txt": "}{\n"},
            [False],
            id="braces in a string",
        ),
        pytest.param(ONE + " and more", {}, [True], id="other text"),
        pytest.param("so " + ONE + TWO, {}, [True], id="other text before"),
        pytest.param(ONE + TWO[:-5], {}, [True], id="half an object"),
        pytest.param(ONE + "[]", {}, [True], id="a list"),
        pytest.param(ONE + "[" * 100_000, {}, [True], id="too deep"),
    ],
)
async def test_only_whole_objects_in_a_row_are_calls(
    server: FakeServer,
    settings: dict[str, Any],
    arguments: str,
    expected: dict[str, str],
    errors: list[bool],
) -> None:
    server.reply(*openai_tools([openai_call("bash", arguments, index=0, id="call_1")]))
    server.reply(*openai_reply("Done"))
    async with await create_agent_session(
        model="local/local-1", settings=settings
    ) as session:
        await session.prompt("Go")
        assert session.last_assistant_text == "Done"
    results = [m for m in session.messages if m["role"] == "toolResult"]
    assert [result["isError"] for result in results] == errors
    assert files() == expected


async def test_calls_around_a_joined_one_keep_their_order(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    """An extension sees and can block each of them."""
    commands = [f"echo {n} >> {n}.txt" for n in range(6)]
    pairs = ["".join(map(bash, commands[n : n + 2])) for n in (0, 2, 4)]
    server.reply(
        *openai_tools(
            [openai_call("bash", pairs[0][:30], index=0, id="a")],
            [openai_call(None, pairs[0][30:], index=0)],
            [openai_call("bash", pairs[1], index=1, id="b")],
            [openai_call("bash", pairs[2], index=2, id="c")],
        )
    )
    server.reply(*openai_reply("Done"))
    seen: list[object] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("tool_call")
        def check(
            event: ToolCallEvent, ctx: ExtensionContext
        ) -> ToolCallDecision | None:
            seen.append(event["input"]["command"])
            return {"block": True, "reason": "No"} if len(seen) == 2 else None

    async with await create_agent_session(
        model="local/local-1", settings=settings, extensions=[extension]
    ) as session:
        await session.prompt("Go")
    assert seen == commands
    assert sorted(files()) == ["0.txt", "2.txt", "3.txt", "4.txt", "5.txt"]
    results = [m for m in session.messages if m["role"] == "toolResult"]
    assert [result["isError"] for result in results] == [False, True, *[False] * 4]
    ids = [result["toolCallId"] for result in results]
    assert ids[::2] == ["a", "b", "c"]
    assert len(set(ids)) == 6
