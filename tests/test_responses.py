"""OpenAI's Responses API. The fake server refuses what the real one would refuse."""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fake_server import (
    Barrier,
    FakeServer,
    Reply,
    ResponsesHistory,
    anthropic_reply,
    anthropic_tools,
    openai_call,
    openai_reply,
    openai_tools,
    responses_call,
    responses_end,
    responses_item,
    responses_message,
    responses_reasoning,
    responses_reply,
    responses_start,
    sse,
)
from test_cli import run

from ppi import AgentEvent, AssistantMessage, SettingsError, create_agent_session

LUNA = "openai/gpt-6-luna"


@pytest.fixture
def settings(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """All three APIs, served by the fake server."""
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    return {
        "defaultModel": LUNA,
        "providers": {
            "openai": {"baseUrl": f"{server.url}/v1"},
            "local": {"baseUrl": f"{server.url}/v1", "models": [{"id": "local-1"}]},
        },
    }


def saved_messages(path: Path | None) -> list[dict[str, Any]]:
    assert path
    entries = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    return [entry["message"] for entry in entries if entry["type"] == "message"]


async def ask(settings: dict[str, Any], prompt: str = "Go") -> AssistantMessage:
    async with await create_agent_session(settings=settings) as session:
        await session.prompt(prompt)
        answer = session.messages[-1]
        assert answer["role"] == "assistant"
        return answer


async def test_aborted_reply_is_recorded_and_not_sent_again(
    server: FakeServer, settings: dict[str, Any], tmp_path: Path
) -> None:
    note = responses_message("msg_1", "Let me")
    done = responses_call("fc_1", "call_a", "bash", '{"command": "touch ran"}')
    cut = responses_call("fc_2", "call_b", "bash", '{"command": "touch ran"}')
    # In one piece, so that both calls have arrived when the text has.
    items = [*responses_item(0, note), *responses_item(1, done)]
    parts = [responses_start(), *items, *responses_item(2, cut)[:2]]
    server.reply("".join(map(str, parts)), Barrier())
    server.reply(*responses_reply(responses_message("msg_2", "Fine")))
    arrived = asyncio.Event()

    def listener(event: AgentEvent) -> None:
        if event["type"] == "message_update":
            arrived.set()

    async with await create_agent_session(settings=settings) as session:
        session.subscribe(listener)
        prompt = asyncio.create_task(session.prompt("Hi"))
        await asyncio.wait_for(arrived.wait(), 5)
        await session.abort()
        await prompt
        *_, user, answer = session.messages
        assert (user["role"], answer["role"]) == ("user", "assistant")
        await session.prompt("Again")
        assert session.last_assistant_text == "Fine"
    assert answer["role"] == "assistant"
    assert answer["stopReason"] == "aborted"
    assert answer.get("errorMessage") == "This operation was aborted"
    said, whole, half = answer["content"]
    assert said["type"] == "text"
    assert said["text"] == "Let me"
    assert whole["type"] == "toolCall"
    assert half["type"] == "toolCall"
    assert whole["arguments"] == {"command": "touch ran"}
    assert '{"comm' in half.get("argumentsError", "")
    assert not (tmp_path / "project" / "ran").exists()
    roles = [item["role"] for item in server.requests[1].body["input"]]
    assert roles == ["system", "user", "user"]


async def test_text_reasoning_and_calls_stream_and_go_back(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    thought = responses_reasoning("rs_1", "Two commands")
    calls = [
        responses_call("fc_1", "call_a", "bash", '{"command": "echo one"}'),
        responses_call("fc_2", "call_b", "bash", '{"command": "echo two"}'),
    ]
    note = responses_message("msg_1", "Let me look", phase="commentary")
    server.reply(*responses_reply(thought, note, *calls))
    barrier = Barrier()
    second = responses_reasoning("rs_2")
    final = responses_message("msg_2", "Hello", phase="final_answer")
    server.reply(
        responses_start(),
        *responses_item(0, second),
        *responses_item(1, final, barrier),
        responses_end(),
    )
    server.reply(*responses_reply(responses_message("msg_3", "Bye")))
    deltas: asyncio.Queue[str] = asyncio.Queue()

    def listener(event: AgentEvent) -> None:
        if event["type"] == "message_update":
            deltas.put_nowait(event["assistantMessageEvent"]["delta"])

    async with await create_agent_session(settings=settings) as session:
        session.subscribe(listener)
        prompt = asyncio.create_task(session.prompt("Go"))
        received = [await asyncio.wait_for(deltas.get(), 5) for _ in range(3)]
        assert received == ["Let m", "e look", "He"]
        assert not prompt.done()
        barrier.release()
        await prompt
        await session.prompt("Leave")

    first, _, last = server.requests
    assert first.path == "/v1/responses"
    assert first.headers["authorization"] == "Bearer openai-secret"
    system, *conversation = last.body.pop("input")
    assert system["role"] == "system"
    assert "<cwd>" in system["content"]
    read, bash, *_ = last.body.pop("tools")
    assert bash["name"] == "bash"
    assert read.keys() == {"type", "name", "description", "parameters", "strict"}
    # Without it, the API would make optional arguments required.
    assert read["strict"] is False
    assert last.body == {
        "model": "gpt-6-luna",
        "stream": True,
        "store": False,
        "max_output_tokens": 128000,
        "reasoning": {"effort": "medium", "summary": "auto"},
        "include": ["reasoning.encrypted_content"],
    }

    def said(text: str) -> dict[str, Any]:
        return {"role": "user", "content": [{"type": "input_text", "text": text}]}

    # Everything goes back as it came, in the same order.
    assert conversation == [
        *(said("Go"), thought, note, *calls),
        {"type": "function_call_output", "call_id": "call_a", "output": "one\n"},
        {"type": "function_call_output", "call_id": "call_b", "output": "two\n"},
        *(second, final, said("Leave")),
    ]

    # Saved in pi's format, so what the model needs back is not lost.
    answer, result = saved_messages(session.session_file)[2:4]
    assert answer["api"] == "openai-responses"
    assert answer["stopReason"] == "toolUse"
    assert answer["responseId"] == "resp_1"
    thinking, text, call, _ = answer["content"]
    assert thinking["thinking"] == "Two commands"
    assert json.loads(thinking["thinkingSignature"]) == thought
    assert text["text"] == "Let me look"
    assert json.loads(text["textSignature"]) == {
        **{"v": 1, "id": "msg_1", "phase": "commentary"}
    }
    assert call == {
        **{"type": "toolCall", "id": "call_a|fc_1", "name": "bash"},
        "arguments": {"command": "echo one"},
    }
    assert result["toolCallId"] == "call_a|fc_1"


async def test_api_setting_chooses_the_api(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    settings["providers"]["openai"]["api"] = "openai-completions"
    settings["providers"]["local"]["api"] = "openai-responses"
    server.reply(*openai_reply("Hello"))
    server.reply(*responses_reply(responses_message("msg_1", "Hello")))
    assert (await ask(settings))["api"] == "openai-completions"
    settings["defaultModel"] = "local/local-1"
    assert (await ask(settings))["api"] == "openai-responses"
    chat, responses = server.requests
    assert (chat.path, responses.path) == ("/v1/chat/completions", "/v1/responses")
    # Not every model accepts these, and nothing is known about this one.
    assert not {"reasoning", "include", "max_output_tokens"} & responses.body.keys()


@pytest.mark.parametrize(
    ("provider", "api"),
    [
        ("openai", "anthropic-messages"),
        ("local", "responses"),
        ("anthropic", "openai-responses"),
    ],
)
async def test_api_that_a_provider_cannot_use_is_refused(
    provider: str, api: str
) -> None:
    settings = {"providers": {provider: {"baseUrl": "http://127.0.0.1:1", "api": api}}}
    with pytest.raises(SettingsError, match=f'providers.{provider}.api must be "'):
        await create_agent_session(settings=settings)


@pytest.mark.parametrize(
    ("usage", "tier", "expected"),
    [
        ((1000, 600, 100, 200), "default", 0.0001485),
        ((1000, 600, 100, 200), "priority", 0.000297),
        ((1000, 600, 100, 200), "flex", 0.00007425),
        ((272_000, 0, 0, 0), None, 0.0272),
        # Above it, the whole request has the other price.
        ((272_001, 0, 0, 0), None, 0.0544002),
    ],
)
async def test_usage_and_cost_are_recorded(
    server: FakeServer,
    settings: dict[str, Any],
    usage: tuple[int, int, int, int],
    tier: str | None,
    expected: float,
) -> None:
    input_, cached, written, output = usage
    raw = {
        "input_tokens": input_,
        "input_tokens_details": {
            **{"cached_tokens": cached, "cache_write_tokens": written}
        },
        "output_tokens": output,
        "output_tokens_details": {"reasoning_tokens": 50},
        "total_tokens": input_ + output,
    }
    server.reply(
        responses_start(),
        *responses_item(0, responses_message("msg_1", "Hello")),
        responses_end(usage=raw, service_tier=tier),
    )
    recorded = (await ask(settings))["usage"]
    assert recorded["cost"]["total"] == pytest.approx(expected)
    assert recorded == {
        "cost": recorded["cost"],
        "input": input_ - cached - written,
        "output": output,
        "cacheRead": cached,
        "cacheWrite": written,
        "reasoning": 50,
        "totalTokens": input_ + output,
    }


TOUCH = responses_call("fc_1", "call_a", "bash", '{"command": "touch ran"}')
FAILED = {"code": "server_error", "message": "Oops openai-secret"}


@pytest.mark.parametrize(
    ("ending", "stop_reason", "expected"),
    [
        pytest.param(
            [responses_end("incomplete", incomplete_details={"reason": why})],
            *(stop, text),
            id=why,
        )
        for why, stop, text in [
            ("max_output_tokens", "length", ""),
            ("content_filter", "error", "openai ended the reply with: content_filter"),
        ]
    ]
    + [
        pytest.param(
            [responses_end("failed", error=FAILED, usage=None)],
            *("error", "openai error: server_error: Oops [API key]"),
            id="failed",
        ),
        pytest.param(
            [responses_end("failed", error=None, usage=None)],
            *("error", "openai ended the reply with: failed"),
            id="failed without a reason",
        ),
        pytest.param(
            [sse({"type": "error", "param": None, **FAILED})],
            *("error", "openai error: server_error: Oops [API key]"),
            id="error event",
        ),
        pytest.param(
            [sse({"type": "error", "error": FAILED})],
            *("error", "openai error: server_error: Oops [API key]"),
            id="nested error event",
        ),
        pytest.param([], *("error", "stream ended before the reply did"), id="cut"),
        pytest.param(
            [sse({"type": "response.cancelled"})],
            *("error", "stream ended before the reply did"),
            id="unknown event",
        ),
    ],
)
@pytest.mark.parametrize("is_whole", [True, False])
@pytest.mark.usefixtures("no_retries")
async def test_call_in_a_reply_that_did_not_complete_does_not_run(
    server: FakeServer,
    settings: dict[str, Any],
    ending: list[str],
    stop_reason: str,
    expected: str,
    is_whole: bool,
) -> None:
    thought = responses_item(0, responses_reasoning("rs_1"))
    parts = responses_item(1, TOUCH)
    if not is_whole:
        # Added, and the first half of the arguments.
        parts = parts[:2]
    server.reply(responses_start(), *thought, *parts, *ending)
    server.reply(*responses_reply(responses_message("msg_1", "Fine")))
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("Go")
        if stop_reason == "error":
            await session.prompt("Again")
        assert session.last_assistant_text == "Fine"
    answer = session.messages[2]
    assert answer["role"] == "assistant"
    assert answer["stopReason"] == stop_reason
    assert expected in answer.get("errorMessage", "")
    call = answer["content"][-1]
    assert call["type"] == "toolCall"
    assert ("argumentsError" in call) is not is_whole
    assert not await asyncio.to_thread(Path("ran").exists)
    if ending and "incomplete" in ending[0]:
        assert answer["usage"]["totalTokens"] == 1200


@pytest.mark.parametrize(
    ("event", "response", "stop_reason"),
    [
        ("completed", {"status": "failed"}, "error"),
        ("completed", {"status": "cancelled"}, "error"),
        ("completed", {"status": "in_progress"}, "error"),
        ("completed", {"status": "incomplete"}, "error"),
        ("completed", {"status": "incomplete", "reason": "content_filter"}, "error"),
        (
            "completed",
            {"status": "incomplete", "reason": "max_output_tokens"},
            "length",
        ),
        ("incomplete", {"status": "completed"}, "error"),
        ("incomplete", {}, "error"),
        ("failed", {"status": "failed", "reason": "max_output_tokens"}, "error"),
        ("completed", {"status": "completed"}, "toolUse"),
        ("completed", {}, "toolUse"),
    ],
)
async def test_only_a_reply_that_really_completed_runs_its_calls(
    server: FakeServer,
    settings: dict[str, Any],
    event: str,
    response: dict[str, str],
    stop_reason: str,
) -> None:
    body: dict[str, Any] = {"id": "r"} | response
    if reason := body.pop("reason", None):
        body["incomplete_details"] = {"reason": reason}
    end = sse({"type": f"response.{event}", "response": body})
    server.reply(responses_start(), *responses_item(0, TOUCH), end)
    server.reply(*responses_reply(responses_message("msg_1", "Fine")))
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("Go")
    answer = session.messages[2]
    assert answer["role"] == "assistant"
    assert answer["stopReason"] == stop_reason
    has_run = await asyncio.to_thread(Path("ran").exists)
    assert has_run is (stop_reason == "toolUse")


async def test_encrypted_reasoning_may_come_in_the_last_event(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    """Azure sends it there."""
    thought = responses_reasoning("rs_1", "Hm")
    bare = {k: v for k, v in thought.items() if k != "encrypted_content"}
    call = responses_call("fc_1", "call_a", "bash", '{"command": "echo hi"}')
    server.reply(
        responses_start(),
        *responses_item(0, bare),
        *responses_item(1, call),
        responses_end(output=[thought, call]),
    )
    server.reply(*responses_reply(responses_message("msg_1", "Done")))
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("Go")
        assert session.last_assistant_text == "Done"
    assert server.requests[1].body["input"][2] == thought


async def test_message_without_an_id_is_accepted(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    item = responses_message("msg_1", "Hello", phase="final_answer")
    del item["id"]
    server.reply(*responses_reply(item))
    server.reply(*responses_reply(responses_message("msg_2", "Bye")))
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("Go")
        assert session.last_assistant_text == "Hello"
        await session.prompt("Leave")
        assert session.last_assistant_text == "Bye"
    assert server.requests[1].body["input"][2] == {
        **{"role": "assistant", "content": "Hello"}
    }


@pytest.mark.parametrize(
    ("model", "tier", "factor"),
    [
        *(("gpt-5.5", "priority", 2.5), ("gpt-5.5", "fast", 2.5)),
        *(("gpt-5.5", "flex", 0.5), ("gpt-5.5", "default", 1)),
        ("gpt-6-luna", "fast", 2),
    ],
)
async def test_service_tier_has_its_price(
    server: FakeServer, settings: dict[str, Any], model: str, tier: str, factor: float
) -> None:
    prices = {"input": 1, "output": 1, "cacheRead": 1, "cacheWrite": 1}
    settings["providers"]["openai"]["models"] = [{"id": model, "cost": prices}]
    settings["defaultModel"] = f"openai/{model}"
    server.reply(
        responses_start(),
        *responses_item(0, responses_message("msg_1", "Hello")),
        responses_end(service_tier=tier),
    )
    # 1,200 tokens at 1 USD per million.
    total = (await ask(settings))["usage"]["cost"]["total"]
    assert total == pytest.approx(0.0012 * factor)


def test_fake_server_refuses_what_the_real_one_would() -> None:
    history = ResponsesHistory()
    thought, message = responses_reasoning("rs_1"), responses_message("msg_1", "Hi")
    bare = {**responses_reasoning("rs_2"), "encrypted_content": None}
    call = responses_call("fc_1", "call_a", "bash", "{}")
    output = {"type": "function_call_output", "call_id": "call_a", "output": "ok"}
    user = {"role": "user", "content": "Go"}
    # Several events may share a chunk.
    events = [
        *responses_item(0, thought),
        *(responses_item(1, message) + responses_item(2, bare)),
    ]
    history.learn("m", Reply(("".join(map(str, events)),), 200, ""))

    def refusal(*items: dict[str, Any]) -> str:
        return history.refuse({"model": "m", "input": list(items)}) or ""

    assert refusal(user, thought, message, call, output, user) == ""
    assert "required 'reasoning'" in refusal(message)
    assert "required following" in refusal(thought)
    assert "required following" in refusal(thought, user)
    assert "encrypted" in refusal(bare, call, output)
    assert "encrypted" in refusal({**thought, "encrypted_content": "other"}, message)
    assert "No tool output" in refusal(call)
    assert "No tool output" in refusal(call, user, output)
    assert "No tool call" in refusal(output, call)
    assert "Duplicate" in refusal(call, output, call)
    assert "'type'" in refusal({"text": "Hi"})
    assert "'type'" in refusal({"type": "typo"})
    assert "'call_id'" in refusal(
        {"type": "function_call", "name": "x", "arguments": ""}
    )
    assert "'id'" in refusal({"type": "reasoning"})
    longest = {**message, "id": "msg_" + "x" * 60}
    assert refusal(longest) == ""
    assert "Invalid 'id'" in refusal({**longest, "id": "msg_" + "x" * 61})


async def test_call_without_an_end_in_a_complete_reply_is_an_error(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    server.reply(responses_start(), *responses_item(0, TOUCH)[:-1], responses_end())
    answer = await ask(settings)
    assert answer["stopReason"] == "error"
    assert "did not finish the call of bash" in answer.get("errorMessage", "")


async def test_reasoning_that_nothing_follows_is_not_sent_again(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    """The limit can end a reply while the model still thinks. The API wants no such item."""
    reason = {"reason": "max_output_tokens"}
    server.reply(
        responses_start(),
        *responses_item(0, responses_reasoning("rs_1")),
        responses_end("incomplete", incomplete_details=reason),
    )
    server.reply(*responses_reply(responses_message("msg_1", "Fine")))
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("Go")
        await session.prompt("Again")
        assert session.last_assistant_text == "Fine"


async def test_refusal_is_the_answer(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    item = responses_message("msg_1", "")
    refusal = item | {"content": [{"type": "refusal", "refusal": "I cannot"}]}
    server.reply(
        responses_start(),
        sse({"type": "response.output_item.added", "output_index": 0, "item": item}),
        sse({"type": "response.refusal.delta", "output_index": 0, "delta": "I cannot"}),
        sse({"type": "response.output_item.done", "output_index": 0, "item": refusal}),
        responses_end(),
    )
    (block,) = (await ask(settings))["content"]
    assert block["type"] == "text"
    assert block["text"] == "I cannot"


async def test_conversation_goes_on_with_each_api_and_model(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    """Every provider uses the same call ID, and the last request holds all of them."""
    echo = '{"command": "echo hi"}'

    def responses(number: int) -> list[str | Barrier]:
        return responses_reply(
            responses_reasoning(f"rs_{number}", "Hm"),
            responses_message(f"msg_{number}", "Well"),
            responses_call(f"fc_{number}", "call_1", "bash", echo),
        )

    chat = openai_tools([openai_call("bash", echo, index=0, id="call_1")])
    models = {
        LUNA: responses(1),
        "local/local-1": chat,
        "openai/gpt-6.2-sol": responses(2),
        "claude-opus-5-6": anthropic_tools(("bash", echo)),
    }
    replies = [*models.values(), responses(3), chat]
    for reply in replies:
        server.reply(*reply)
    server.reply(*anthropic_reply("Done"))
    order = iter([*list(models)[1:], LUNA, "local/local-1", "claude-opus-5-6"])
    async with await create_agent_session(settings=settings) as session:

        def switch(event: AgentEvent) -> None:
            if event["type"] == "turn_end" and event["toolResults"]:
                session.set_model(next(order))

        session.subscribe(switch)
        await session.prompt("Go")
        assert session.last_assistant_text == "Done"

    # Luna gets its own reasoning and item IDs back, and only those.
    items = server.requests[4].body["input"]
    assert [item["id"] for item in items if "id" in item] == ["rs_1", "msg_1", "fc_1"]
    asked = [item["call_id"] for item in items if item.get("type") == "function_call"]
    assert len(set(asked)) == 4
    assert asked == [i["call_id"] for i in items if "output" in i]

    blocks = [b for m in server.requests[6].body["messages"] for b in m["content"]]
    used = [block["id"] for block in blocks if block["type"] == "tool_use"]
    assert len(set(used)) == 6
    assert used == [b["tool_use_id"] for b in blocks if b["type"] == "tool_result"]
    assert "thinking" not in {block["type"] for block in blocks}

    ids = [m["toolCallId"] for m in session.messages if m["role"] == "toolResult"]
    assert ids[0] == "call_1|fc_1"
    assert len(set(ids)) == 6


def test_command_uses_tools_through_responses(
    server: FakeServer, settings: dict[str, Any], tmp_path: Path
) -> None:
    path = tmp_path / "home" / ".ppi" / "settings.json"
    path.parent.mkdir()
    path.write_text(json.dumps(settings), encoding="utf-8")
    call = responses_call("fc_1", "call_a", "bash", '{"command": "echo hi"}')
    server.reply(*responses_reply(responses_reasoning("rs_1"), call))
    server.reply(*responses_reply(responses_message("msg_1", "Hi")))
    result = run("--usage", "-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Hi\n")
    assert "Cost: $0.0003" in result.stderr
