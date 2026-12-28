"""Together: `fallback` and a compaction whose summary keeps failing (#42).

A model that `fallback` switched to has a small context window, so the conversation is
compacted first. When the request for the summary keeps failing for now, the provider
refuses the long request. That is an outage as well, so the next model is asked.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, openai_call, openai_reply, openai_tools
from test_builtin import put
from test_cli import run
from test_compaction_settings import PRICES, counted
from test_sessions import read_all

NAME = "builtin:fallback"
NORMAL = "coding assistant"
"""The start of the system prompt of a request, by which the server tells requests apart."""
SUMMARY = "summarization assistant"
OVERLOADED = json.dumps({"error": {"message": "Overloaded"}})
TOO_LONG = json.dumps(
    {
        "error": {
            "message": "prompt is too long: 26000 tokens > 20000 maximum",
            "type": "context_length_exceeded",
        }
    }
)


def settings(server: FakeServer, **more: Any) -> None:
    put(
        Path.home() / ".ppi" / "settings.json",
        {
            "defaultProvider": "local",
            "defaultModel": "big",
            "retry": {"baseDelayMs": 20},
            "providers": {
                "local": {
                    "baseUrl": f"{server.url}/v1",
                    "apiKey": "$LOCAL_KEY",
                    "models": [
                        {"id": "big", "contextWindow": 100_000, "cost": PRICES},
                        {"id": "small", "contextWindow": 20_000, "cost": PRICES},
                        {"id": "tiny", "contextWindow": 20_000, "cost": PRICES},
                    ],
                }
            },
            **more,
        },
    )


def long_conversation(server: FakeServer, turns: int = 6) -> None:
    """Six prompts of about 4,000 tokens each, which only the big model can hold."""
    for number in range(turns):
        server.reply(
            *counted(openai_reply(f"Answer {number}"), 4200 * (number + 1)),
            to=NORMAL,
        )
        result = run(*(["-c"] if number else []), "-p", f"{number} " + "x" * 16_000)
        assert (result.returncode, result.stdout) == (0, f"Answer {number}\n"), (
            result.stderr
        )


@pytest.fixture(autouse=True)
def key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_KEY", "local-secret")


def asked(server: FakeServer) -> list[tuple[str, bool]]:
    """The model of each request, and whether it was one for a summary."""
    found = []
    for request in server.requests:
        body = json.dumps(request.body)
        found.append((str(request.body["model"]), SUMMARY in body[:300]))
    return found


def saved() -> Path:
    (path,) = (Path.home() / ".ppi" / "sessions").glob("*/*.jsonl")
    return path


def test_the_next_model_is_asked_when_the_summary_keeps_failing(
    server: FakeServer,
) -> None:
    """`docs/reference/built-in-extensions.md`, Fallback: "If the last attempt fails too,
    the model is switched to the one after the present one in the list, you are told, and
    the agent goes on with the same work. The new model gets its own retries, and so on
    down the list."
    """
    settings(
        server,
        extensions=[NAME],
        fallbackModels=["big", "small", "tiny"],
    )
    long_conversation(server)
    server.requests.clear()
    # The big model is down for good.
    for _ in range(4):
        server.reply(OVERLOADED, status=529, to=NORMAL)
    # The small model is asked for a summary: down for good, twice.
    for _ in range(4):
        server.reply(OVERLOADED, status=529, to=SUMMARY)
    # So the long request goes out as it is, and the provider refuses it.
    server.reply(TOO_LONG, status=400, to=NORMAL)
    for _ in range(4):
        server.reply(OVERLOADED, status=529, to=SUMMARY)
    # The tiny model, which is next in the list, would do it.
    server.reply(*openai_reply("The summary"), to=SUMMARY)
    server.reply(*openai_reply("Done at last"), to=NORMAL)

    result = run("-c", "-p", "Now do it")

    assert (result.returncode, result.stdout) == (0, "Done at last\n"), result.stderr
    assert "local/small keeps failing. Going on with local/tiny." in result.stderr
    assert "tiny" in [model for model, _ in asked(server)]
    assert [
        entry["modelId"]
        for entry in read_all(saved())
        if entry["type"] == "model_change"
    ][-1] == "tiny"


def test_no_model_is_asked_after_a_refused_summary(server: FakeServer) -> None:
    """That is a mistake to fix, and not an outage."""
    settings(server, extensions=[NAME], fallbackModels=["small", "tiny"])
    long_conversation(server)
    server.requests.clear()
    refused = json.dumps({"error": {"message": "No such parameter"}})
    for _ in range(2):
        server.reply(refused, status=400, to=SUMMARY)
    server.reply(TOO_LONG, status=400, to=NORMAL)

    result = run("-c", "--model", "small", "-p", "Now do it")

    assert result.returncode == 1
    assert "keeps failing" not in result.stderr
    assert {model for model, _ in asked(server)} == {"small"}


def test_the_request_is_kept_when_fallback_says_go_on(server: FakeServer) -> None:
    """The message that `fallback` sends is not the request of the user (#74).

    The big model reads a big file three times and then has an outage. The small one
    that goes on with the work has a small context window: the conversation is
    compacted before its first answer and again after its first read, in the middle of
    the turn, with the message of `fallback` in it.
    """
    settings(server, extensions=[NAME], fallbackModels=["big", "small"])
    Path("big.txt").write_text("y" * 32_000, encoding="utf-8")
    read = openai_tools([openai_call("read", json.dumps({"path": "big.txt"}))])
    for number in range(3):
        server.reply(*counted(read, 20_000 * (number + 1)))
    for _ in range(4):
        server.reply(OVERLOADED, status=529)
    # The requests come in this order: the summary, a read by the small model, two
    # summaries of what it read, because its turn is cut in two, and the answer.
    server.reply(*openai_reply("The summary"))
    server.reply(*counted(read, 19_000))
    server.reply(*openai_reply("The second summary"))
    server.reply(*openai_reply("The turn"))
    server.reply(*counted(openai_reply("Done at last"), 10_000))

    result = run("-p", 'Write answer.json with exactly the key "khoa_mau".')

    assert (result.returncode, result.stdout) == (0, "Done at last\n"), result.stderr
    assert "local/big keeps failing. Going on with local/small." in result.stderr
    assert result.stderr.count("Summarizing") == 2
    asked = [
        (request.body["model"], SUMMARY in json.dumps(request.body)[:300])
        for request in server.requests
    ]
    assert asked == [("big", False)] * 7 + [
        ("small", True),
        ("small", False),
        ("small", True),
        ("small", True),
        ("small", False),
    ]
    entries = read_all(saved())
    (request,) = [
        entry
        for entry in entries
        if entry["type"] == "message" and "khoa_mau" in json.dumps(entry["message"])
    ]
    (go_on,) = [
        entry
        for entry in entries
        if entry["type"] == "message"
        and "keeps failing" in json.dumps(entry["message"])
    ]
    notes = [
        entry["data"]
        for entry in entries
        if entry.get("customType") == "ppi.audit"
        and entry["data"].get("kind") == "user_message_sent"
    ]
    assert notes == [
        {
            "kind": "user_message_sent",
            "extension": NAME,
            "event": "agent_settled",
            "entryId": go_on["id"],
        }
    ]
    first, second = [entry for entry in entries if entry["type"] == "compaction"]
    assert first["requestEntryId"] == request["id"]
    # The second one has the message of `fallback` as the last message of the user.
    assert second["requestEntryId"] == request["id"]
    places = [entry["id"] for entry in entries]
    assert (
        places.index(first["id"])
        < places.index(go_on["id"])
        < places.index(second["id"])
    )
    body = server.requests[-1].body["messages"]
    texts = [json.dumps(message) for message in body]
    # The system prompt, the summary, then the request word for word, once.
    assert [message["role"] for message in body[:3]] == ["system", "user", "user"]
    assert "khoa_mau" in texts[2]
    assert sum("khoa_mau" in one for one in texts) == 1
    assert "keeps failing" not in "".join(texts[1:])
