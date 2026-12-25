"""An answer is kept when its token counts cannot be read (#56).

A count is a whole number from zero, a text of digits, or a number such as `12.0`.
Anything else counts as not reported. The rule is `count` in `ppi._models`, and the
three protocols use it for every count they read, also those in the details.
"""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fake_server import (
    Barrier,
    Drop,
    FakeServer,
    anthropic_block,
    anthropic_reply,
    anthropic_text,
    openai_call,
    openai_chunk,
    openai_reply,
    openai_tools,
    responses_call,
    responses_message,
    responses_reply,
)
from test_cli import run
from test_sessions import read

COUNTS = [
    pytest.param("12", id="digits"),
    pytest.param(12.0, id="whole-float"),
    pytest.param(12.5, id="fraction"),
    pytest.param(-1, id="negative"),
    pytest.param(True, id="true"),
    pytest.param([12], id="list"),
    pytest.param({"n": 12}, id="object"),
    pytest.param("twelve", id="text"),
    pytest.param(float("nan"), id="nan"),
    pytest.param(float("inf"), id="infinity"),
    pytest.param(10**400, id="400-digits"),
    pytest.param("9" * 5000, id="text-of-5000-digits"),
    pytest.param(10**307, id="too-large-for-a-sum"),
]
"""What a server may send instead of a count. The first two are counts, the rest not."""

PROTOCOLS = ("anthropic", "chat", "responses")
NOT_OBJECTS = [
    pytest.param([12], id="list"),
    pytest.param("12", id="text"),
    pytest.param(12, id="number"),
]


@pytest.fixture
def settings(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two OpenAI-compatible providers, one on each API, at the fake server."""
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-key")
    providers = {name: {"baseUrl": f"{server.url}/v1"} for name in ("local", "openai")}
    folder = tmp_path / "home" / ".ppi"
    folder.mkdir()
    (folder / "settings.json").write_text(
        json.dumps({"providers": providers}), encoding="utf-8"
    )


def model(protocol: str) -> tuple[str, ...]:
    return {
        "anthropic": (),
        "chat": ("--model", "local/local-1"),
        "responses": ("--model", "openai/gpt-6-luna"),
    }[protocol]


def event(kind: str, data: dict[str, Any]) -> str:
    return f"event: {kind}\ndata: {json.dumps(data)}\n\n"


def plain(parts: list[str | Barrier]) -> list[str]:
    """The parts of an answer of the fake server, which are all text here."""
    assert all(isinstance(part, str) for part in parts)
    return [part for part in parts if isinstance(part, str)]


def completed(parts: list[str | Barrier], usage: dict[str, Any]) -> list[str]:
    """A Responses answer whose last event carries the given usage."""
    answer = plain(parts)
    last: dict[str, Any] = json.loads(
        answer[-1].removeprefix("event: response.completed\ndata: ")
    )
    last["response"]["usage"] = usage
    answer[-1] = event("response.completed", last)
    return answer


def anthropic_answer(
    output: Any, input_: Any = 25, text: str = "Hello", cache: Any = None
) -> list[str]:
    """An answer whose usage is as given, in both places Anthropic sends it."""
    usage: dict[str, Any] = {"input_tokens": input_, "output_tokens": output}
    if cache is not None:
        usage["cache_read_input_tokens"] = cache
    start = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [],
        "model": "claude-opus-5-6",
        "stop_reason": None,
        "stop_sequence": None,
        "usage": usage,
    }
    return [
        event("message_start", {"type": "message_start", "message": start}),
        *plain(anthropic_text(0, text)),
        event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": usage,
            },
        ),
        event("message_stop", {"type": "message_stop"}),
    ]


def chat_answer(output: Any, input_: Any = 100, text: str = "Hello") -> list[str]:
    usage = {"prompt_tokens": input_, "completion_tokens": output}
    return [
        openai_chunk({"role": "assistant", "content": ""}),
        openai_chunk({"content": text}),
        openai_chunk(finish_reason="stop"),
        openai_chunk(choices=[], usage=usage),
        "data: [DO" + "NE]\n\n",
    ]


def responses_answer(output: Any, input_: Any = 100, text: str = "Hello") -> list[str]:
    usage = {"input_tokens": input_, "output_tokens": output}
    return completed(responses_reply(responses_message("msg_1", text)), usage)


ANSWER: dict[str, Callable[..., list[str]]] = {
    "anthropic": anthropic_answer,
    "chat": chat_answer,
    "responses": responses_answer,
}

DONE: dict[str, Callable[[], list[str | Barrier]]] = {
    "anthropic": lambda: anthropic_reply("Done"),
    "chat": lambda: openai_reply("Done"),
    "responses": lambda: responses_reply(responses_message("msg_2", "Done")),
}


def answers(tmp_path: Path) -> list[dict[str, Any]]:
    """The assistant messages of the session, without the audit."""
    (path,) = (tmp_path / "home" / ".ppi" / "sessions").rglob("*.jsonl")
    return [
        entry["message"]
        for entry in read(path)
        if (entry.get("message") or {}).get("role") == "assistant"
    ]


def assert_whole_and_not_negative(usage: dict[str, Any]) -> None:
    for name in (
        "input",
        "output",
        "cacheRead",
        "cacheWrite",
        "totalTokens",
        "reasoning",
    ):
        if name in usage:
            # A boolean is an int in Python, but not a count.
            assert type(usage[name]) is int, (name, usage[name])
            assert usage[name] >= 0, (name, usage[name])
    for name, cost in usage["cost"].items():
        assert cost >= 0, (name, cost)


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("value", COUNTS)
def test_odd_count_keeps_the_answer(
    server: FakeServer, settings: None, tmp_path: Path, protocol: str, value: Any
) -> None:
    server.reply(*ANSWER[protocol](value))
    result = run("-p", "Hi", *model(protocol))
    assert (result.returncode, result.stdout) == (0, "Hello\n"), result.stderr
    assert "unexpected response" not in result.stderr
    (usage,) = [m["usage"] for m in answers(tmp_path)]
    assert_whole_and_not_negative(usage)
    # A text of digits and 12.0 count as 12. Anything else as not reported.
    expected = 12 if value in ("12", 12.0) else 0
    assert usage["output"] == expected
    assert usage["input"] == {"anthropic": 25, "chat": 100, "responses": 100}[protocol]


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("value", COUNTS)
def test_odd_count_with_a_tool_call_runs_the_tool_and_goes_on(
    server: FakeServer, settings: None, tmp_path: Path, protocol: str, value: Any
) -> None:
    arguments = json.dumps({"command": "echo ran > ran.txt"})
    usage = {"output_tokens": value, "completion_tokens": value}
    if protocol == "anthropic":
        call = {"type": "tool_use", "id": "toolu_0", "name": "bash", "input": {}}
        first = [
            event(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": "claude-opus-5-6",
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 25, "output_tokens": 1},
                    },
                },
            ),
            *anthropic_block(
                0,
                call,
                {"type": "input_json_delta", "partial_json": arguments},
            ),
            event(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                    "usage": usage,
                },
            ),
            event("message_stop", {"type": "message_stop"}),
        ]
    elif protocol == "chat":
        parts = openai_tools([openai_call("bash", arguments, index=0)])
        first = [*parts[:-2], openai_chunk(choices=[], usage=usage), parts[-1]]
    else:
        first = completed(
            responses_reply(responses_call("item_1", "call_1", "bash", arguments)),
            usage,
        )
    server.reply(*first)
    server.reply(*DONE[protocol]())
    result = run("-p", "Hi", *model(protocol))
    assert (result.returncode, result.stdout) == (0, "Done\n"), result.stderr
    assert (tmp_path / "project" / "ran.txt").read_text().strip() == "ran"
    first_usage, _ = (m["usage"] for m in answers(tmp_path))
    assert_whole_and_not_negative(first_usage)
    if value in ("12", 12.0):
        assert first_usage["output"] == 12
    else:
        # Anthropic keeps the count of message_start; the others report none.
        assert first_usage["output"] == (1 if protocol == "anthropic" else 0)


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("value", NOT_OBJECTS)
def test_usage_that_is_not_an_object_reports_nothing(
    server: FakeServer, settings: None, tmp_path: Path, protocol: str, value: Any
) -> None:
    first = ANSWER[protocol](15)
    if protocol == "anthropic":
        start = json.loads(first[0].removeprefix("event: message_start\ndata: "))
        start["message"]["usage"] = value
        last = json.loads(first[-2].removeprefix("event: message_delta\ndata: "))
        last["usage"] = value
        first[0], first[-2] = (
            event("message_start", start),
            event("message_delta", last),
        )
    elif protocol == "chat":
        first[-2] = openai_chunk(choices=[], usage=value)
    else:
        first = completed(responses_reply(responses_message("msg_1", "Hello")), value)
    server.reply(*first)
    result = run("-p", "Hi", *model(protocol))
    assert (result.returncode, result.stdout) == (0, "Hello\n"), result.stderr
    (usage,) = [m["usage"] for m in answers(tmp_path)]
    assert_whole_and_not_negative(usage)
    assert usage["totalTokens"] == 0


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("value", NOT_OBJECTS)
def test_details_that_are_not_an_object_report_nothing(
    server: FakeServer, settings: None, tmp_path: Path, protocol: str, value: Any
) -> None:
    if protocol == "anthropic":
        # Anthropic has no details object: its cache counts are counts of their own,
        # and a text of digits counts as 12 like any other count.
        first = anthropic_answer(15, cache=value)
        expected = (25, 15, 12 if value in (12, "12") else 0)
    elif protocol == "chat":
        first = chat_answer(15)
        first[-2] = openai_chunk(
            choices=[],
            usage={
                "prompt_tokens": 100,
                "completion_tokens": 15,
                "prompt_tokens_details": value,
            },
        )
        expected = (100, 15, 0)
    else:
        first = completed(
            responses_reply(responses_message("msg_1", "Hello")),
            {
                "input_tokens": 100,
                "output_tokens": 15,
                "input_tokens_details": value,
                "output_tokens_details": value,
            },
        )
        expected = (100, 15, 0)
    server.reply(*first)
    result = run("-p", "Hi", *model(protocol))
    assert (result.returncode, result.stdout) == (0, "Hello\n"), result.stderr
    (usage,) = [m["usage"] for m in answers(tmp_path)]
    assert_whole_and_not_negative(usage)
    assert (usage["input"], usage["output"], usage["cacheRead"]) == expected
    if protocol != "anthropic":
        assert usage["cacheWrite"] == 0


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_normal_counts_are_read_as_before(
    server: FakeServer, settings: None, tmp_path: Path, protocol: str
) -> None:
    normal = {
        "anthropic": anthropic_reply,
        "chat": openai_reply,
        "responses": lambda text: responses_reply(responses_message("msg_1", text)),
    }[protocol]
    server.reply(*normal("Hello"))
    result = run("-p", "Hi", "--usage", *model(protocol))
    assert (result.returncode, result.stdout) == (0, "Hello\n"), result.stderr
    (usage,) = [m["usage"] for m in answers(tmp_path)]
    assert (
        usage["totalTokens"]
        == {"anthropic": 45, "chat": 1200, "responses": 1200}[protocol]
    )
    # local/local-1 has no prices, so its cost is recorded as zero, as before.
    if protocol != "chat":
        assert usage["cost"]["total"] > 0
    line = [line for line in result.stderr.splitlines() if line.startswith("Tokens")]
    assert line == [
        {
            "anthropic": "Tokens: 30 input (2 cached), 15 output. Cost: $0.0004",
            "chat": "Tokens: 1,000 input (600 cached), 200 output. Cost: unknown",
            "responses": "Tokens: 1,000 input (600 cached), 200 output. Cost: $0.0001",
        }[protocol]
    ]


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_nothing_usable_reported_says_the_counts_are_unknown(
    server: FakeServer, settings: None, tmp_path: Path, protocol: str
) -> None:
    server.reply(*ANSWER[protocol]({"n": 1}, input_={"n": 1}))
    result = run("-p", "Hi", "--usage", *model(protocol))
    assert (result.returncode, result.stdout) == (0, "Hello\n"), result.stderr
    assert (
        "Tokens and cost: unknown, because the provider did not report them."
        in result.stderr.splitlines()
    )


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_a_stream_that_is_broken_off_is_still_an_error_and_tried_again(
    server: FakeServer, settings: None, tmp_path: Path, protocol: str
) -> None:
    first: list[str | Barrier] = list(ANSWER[protocol]("12"))
    # Drop the connection before the event that completes the reply.
    cut = {"anthropic": -3, "chat": -2, "responses": -1}[protocol]
    first = [*first[:cut], Drop(), *first[cut:]]
    server.reply(*first)
    server.reply(*DONE[protocol]())
    result = run("-p", "Hi", *model(protocol))
    assert (result.returncode, result.stdout) == (0, "Hello\nDone\n"), result.stderr
    assert re.search(r"Retrying in [\d.]+ s \(1 of 3\)", result.stderr), result.stderr
    assert len(server.requests) == 2
    failed, done = answers(tmp_path)
    assert failed["stopReason"] == "error"
    assert done["stopReason"] == "stop"
