import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest
from fake_server import (
    MESSAGE_START,
    OPENAI_USAGE,
    Barrier,
    FakeServer,
    anthropic_block,
    anthropic_reply,
    anthropic_stop,
    anthropic_text,
    anthropic_tools,
    openai_call,
    openai_chunk,
    openai_reply,
    openai_tools,
    responses_message,
    responses_reply,
    sse,
)
from test_cli import run

from ppi import (
    AgentEvent,
    APIKeyError,
    AssistantMessage,
    ModelNotFoundError,
    SessionClosedError,
    SessionFileError,
    SettingsError,
    ToolResultMessage,
    create_agent_session,
    load_settings,
)


@pytest.fixture
def settings(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """One OpenAI-compatible provider, `local`, served by the fake server."""
    monkeypatch.setenv("LOCAL_KEY", "local-secret")
    return {
        "defaultProvider": "local",
        "defaultModel": "local-1",
        "providers": {
            "local": {
                "baseUrl": f"{server.url}/v1/",
                "apiKey": "$LOCAL_KEY",
                "models": [
                    {
                        "id": "local-1",
                        "contextWindow": 32000,
                        "maxTokens": 4000,
                        "cost": {
                            **{"input": 1, "output": 10},
                            **{"cacheRead": 0.1, "cacheWrite": 2},
                        },
                    }
                ],
            }
        },
    }


async def test_openai_compatible_endpoint_streams_an_answer(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    barrier = Barrier()
    server.reply(*openai_reply("Hel", barrier, "lo"))
    server.reply(*openai_reply("Bye"))
    deltas: asyncio.Queue[str] = asyncio.Queue()

    def listener(event: AgentEvent) -> None:
        if event["type"] == "message_update":
            deltas.put_nowait(event["assistantMessageEvent"]["delta"])

    async with await create_agent_session(settings=settings) as session:
        session.subscribe(listener)
        prompt = asyncio.create_task(session.prompt("Hi"))
        assert await asyncio.wait_for(deltas.get(), 5) == "Hel"
        assert not prompt.done()
        barrier.release()
        await prompt
        answer = session.messages[-1]
        await session.prompt("Leave")

    assert answer == {
        "timestamp": answer["timestamp"],
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello"}],
        "api": "openai-completions",
        "provider": "local",
        "model": "local-1",
        "responseId": "chatcmpl-1",
        "usage": {
            "input": 300,
            "output": 200,
            "cacheRead": 600,
            "cacheWrite": 100,
            "totalTokens": 1200,
            "cost": {
                "input": pytest.approx(0.0003),
                "output": pytest.approx(0.002),
                "cacheRead": pytest.approx(0.00006),
                "cacheWrite": pytest.approx(0.0002),
                "total": pytest.approx(0.00256),
            },
        },
        "stopReason": "stop",
    }
    request = server.requests[1]
    assert request.path == "/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer local-secret"
    system, *messages = request.body.pop("messages")
    assert system["role"] == "system"
    assert "<cwd>" in system["content"]
    assert messages == [
        {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": [{"type": "text", "text": "Leave"}]},
    ]
    read, bash, *_ = request.body.pop("tools")
    assert bash["function"]["name"] == "bash"
    assert read["type"] == "function"
    assert read["function"].keys() == {"name", "description", "parameters"}
    assert read["function"]["parameters"]["required"] == ["path"]
    assert request.body == {
        "model": "local-1",
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_completion_tokens": 4000,
    }


async def ask(settings: dict[str, Any], model: str | None = None) -> AssistantMessage:
    async with await create_agent_session(model=model, settings=settings) as session:
        await session.prompt("Hi")
        answer = session.messages[-1]
        assert answer["role"] == "assistant"
        return answer


async def test_endpoint_without_a_key_or_known_limits_gets_neither(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    settings["providers"]["local"] = {"baseUrl": f"{server.url}/v1"}
    server.reply(*openai_reply("Hello"))
    assert (await ask(settings))["stopReason"] == "stop"
    assert "authorization" not in server.requests[0].headers
    assert "max_tokens" not in server.requests[0].body


async def test_openai_itself_is_built_in(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    settings = {"providers": {"openai": {"baseUrl": f"{server.url}/v1"}}}
    server.reply(*responses_reply(responses_message("msg_1", "Hello")))
    answer = await ask(settings, "gpt-6.2-sol")
    assert (answer["provider"], answer["model"]) == ("openai", "gpt-6.2-sol")
    assert server.requests[0].headers["authorization"] == "Bearer openai-secret"
    assert server.requests[0].body["max_output_tokens"] == 128000


async def test_reasoning_and_the_model_that_answered_are_recorded(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    server.reply(
        openai_chunk({"role": "assistant", "content": None}, model=None),
        openai_chunk({"reasoning_content": "Let me "}),
        openai_chunk({"reasoning_content": "think"}),
        ": keep-alive\r\n\r\n",
        *openai_reply("Hello", model="local-1-dated"),
    )
    server.reply(*openai_reply("Bye"))
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("Hi")
        answer = session.messages[-1]
        await session.prompt("Leave")
    assert answer["role"] == "assistant"
    assert answer["content"] == [
        {
            "type": "thinking",
            "thinking": "Let me think",
            "thinkingSignature": "reasoning_content",
        },
        {"type": "text", "text": "Hello"},
    ]
    assert answer["model"] == "local-1"
    assert answer.get("responseModel") == "local-1-dated"
    # As in pi, it goes back to the model in the field it came from.
    assert server.requests[1].body["messages"][2] == {
        "role": "assistant",
        "content": "Hello",
        "reasoning_content": "Let me think",
    }


@pytest.mark.parametrize(
    ("status", "parts", "expected"),
    [
        (404, ['{"error":{"message":"No such model"}}'], "error 404: No such model"),
        (400, ['{"error":"Told why"}'], 'error 400: {"error":"Told why"}'),
        (401, ['{"error":{"message":"Bad key local-secret"}}'], "Bad key [API key]"),
        (401, ["x" * 495 + "local-secret"], "error 401: xxx"),
        (200, ['data: {"error":{"message":"Overloaded"}}\n\n'], "error: Overloaded"),
        (200, ['data: {"error":"local-secret"}\n\n'], "error: [API key]"),
        (200, [openai_chunk({"content": "Half"})], "ended before the reply"),
        (200, openai_reply("", finish_reason="content_filter"), "content_filter"),
        (200, openai_reply("", finish_reason="network_error"), "network_error"),
        (200, ["data: {oops\n\n"], "unexpected response"),
        (200, ["data: []\n\n"], "ended before the reply"),
        (200, ['{"choices":[]}'], "providers.local.baseUrl is an OpenAI-compatible"),
        (200, ["<html>\n<p>Welcome"], "not a stream of events"),
        (200, [": keep-alive\n\n"], "ended before the reply"),
        (200, [openai_chunk({"content": "Half"}), 'data: {"cho'], "ended before"),
        (200, [openai_chunk({"content": [{"type": "text"}]})], "not text"),
        (200, ["data: " + "[" * 100_000 + "\n\n"], "unexpected response"),
        (400, ["[" * 100_000], "error 400: [[["),
    ],
)
@pytest.mark.usefixtures("no_retries")
async def test_endpoint_failure_ends_as_an_error_message(
    server: FakeServer,
    settings: dict[str, Any],
    status: int,
    parts: list[str],
    expected: str,
) -> None:
    server.reply(*parts, status=status)
    server.reply(*openai_reply("Fine"))
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("Hi")
        answer = session.messages[-1]
        assert answer["role"] == "assistant"
        assert answer["stopReason"] == "error"
        assert expected in answer.get("errorMessage", "")
        await session.prompt("Retry")
        assert session.last_assistant_text == "Fine"
        assert session.session_file
        saved = session.session_file.read_text(encoding="utf-8")
    assert "local-" + "s" not in saved
    roles = [message["role"] for message in server.requests[1].body["messages"]]
    assert roles == ["system", "user", "user"]


async def test_anthropic_key_is_not_quoted_from_an_error(server: FakeServer) -> None:
    server.reply('{"error":{"message":"invalid dummy-key"}}', status=401)
    assert "invalid [API key]." in (await ask({})).get("errorMessage", "")


async def test_unreachable_endpoint_is_named(settings: dict[str, Any]) -> None:
    settings["providers"]["local"]["baseUrl"] = "http://127.0.0.1:1/v1"
    error = (await ask(settings)).get("errorMessage", "")
    assert "The request to local failed" in error
    assert "providers.local.baseUrl" in error


def saved_entries(path: Path | None) -> list[dict[str, Any]]:
    assert path
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def test_model_can_be_switched_during_a_session(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    server.reply(
        MESSAGE_START,
        *anthropic_block(
            0,
            {"type": "thinking", "thinking": "", "signature": ""},
            {"type": "thinking_delta", "thinking": "Hm"},
            {"type": "signature_delta", "signature": "signed"},
        ),
        *anthropic_text(1, "One"),
        *anthropic_stop(),
    )
    server.reply(openai_chunk({"reasoning": "Well"}), *openai_reply("Two"))
    server.reply(*anthropic_reply("Three"))
    opus = "claude-opus-5-6"
    async with await create_agent_session(model=opus, settings=settings) as session:
        await session.prompt("1")
        session.set_model("local/local-1")
        assert (session.model.provider, session.model.id) == ("local", "local-1")
        assert session.model.context_window == 32000
        await session.prompt("2")
        session.set_model(opus)
        await session.prompt("3")
        usage = session.usage

    # Only the model that thought something can use its thinking, and only its provider
    # would accept it.
    assert server.requests[1].body["messages"][1:] == [
        {"role": "user", "content": [{"type": "text", "text": "1"}]},
        {"role": "assistant", "content": "One"},
        {"role": "user", "content": [{"type": "text", "text": "2"}]},
    ]
    assert "authorization" not in server.requests[2].headers
    assert [
        [block["type"] for block in message["content"]]
        for message in server.requests[2].body["messages"]
    ] == [["text"], ["thinking", "text"], ["text"], ["text"], ["text"]]

    entries = saved_entries(session.session_file)
    assert [
        (entry["provider"], entry["modelId"])
        if entry["type"] == "model_change"
        else (entry["message"]["role"], entry["message"].get("model"))
        for entry in entries
        if entry["type"] in ("model_change", "message")
    ] == [
        ("anthropic", opus),
        ("system", None),
        ("user", None),
        ("assistant", opus),
        ("local", "local-1"),
        ("user", None),
        ("assistant", "local-1"),
        ("anthropic", opus),
        ("user", None),
        ("assistant", opus),
    ]
    ids = [entry["id"] for entry in entries[1:]]
    assert [entry["parentId"] for entry in entries[1:]] == [None, *ids[:-1]]

    assert usage == {
        "input": 25 + 300 + 25,
        "output": 15 + 200 + 15,
        "cacheRead": 2 + 600 + 2,
        "cacheWrite": 3 + 100 + 3,
        "totalTokens": 45 + 1200 + 45,
        "cost": {
            "input": pytest.approx(0.0005),
            "output": pytest.approx(0.0026),
            "cacheRead": pytest.approx(0.0000608),
            "cacheWrite": pytest.approx(0.00023),
            "total": pytest.approx(0.0033908),
        },
    }


async def test_switch_before_the_first_prompt_waits_for_it(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    server.reply(*openai_reply("Hello"))
    async with await create_agent_session(
        model="claude-opus-5-6", settings=settings
    ) as session:
        session.set_model("local-1")
        assert session.usage["totalTokens"] == 0
        assert session.session_file
        assert not session.session_file.exists()
        await session.prompt("Hi")
    changes = [
        entry["modelId"]
        for entry in saved_entries(session.session_file)
        if entry["type"] == "model_change"
    ]
    assert changes == ["claude-opus-5-6", "local-1"]


async def test_failed_switch_changes_nothing(
    server: FakeServer, settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    server.reply(*openai_reply("Hello"))
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("Hi")
        with pytest.raises(ModelNotFoundError, match="local"):
            session.set_model("nonsense")
        monkeypatch.delenv("ANTHROPIC_API_KEY")
        with pytest.raises(APIKeyError, match="ANTHROPIC_API_KEY"):
            session.set_model("claude-opus-5-6")
        assert len(saved_entries(session.session_file)) == 6
        assert session.session_file
        session.session_file.unlink()
        with pytest.raises(SessionFileError):
            session.set_model("local/other")
        assert session.model.id == "local-1"
    with pytest.raises(SessionClosedError):
        session.set_model("local/other")


async def test_switch_during_a_prompt_applies_from_the_next_turn(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    barrier = Barrier()
    call = openai_call("bash", '{"command": "echo hi"}', index=0, id="call_1")
    start, *rest = openai_tools([call])
    server.reply(start, barrier, *rest)
    server.reply(*anthropic_reply("Bye"))
    async with await create_agent_session(settings=settings) as session:
        prompt = asyncio.create_task(session.prompt("Hi"))
        await asyncio.to_thread(barrier.reached.wait, 5)
        session.set_model("claude-opus-5-6")
        barrier.release()
        await prompt
    models = [m["model"] for m in session.messages if m["role"] == "assistant"]
    assert models == ["local-1", "claude-opus-5-6"]
    first, second = server.requests
    assert (first.path, second.path) == ("/v1/chat/completions", "/v1/messages")
    assert first.headers["authorization"] == "Bearer local-secret"
    assert second.headers["x-api-key"] == "dummy-key"
    assert "local-secret" not in str(second)


@pytest.mark.parametrize(
    ("tokens", "expected"), [(100_000, 0.01 + 0.0000075), (100_001, 0.0500380)]
)
async def test_long_request_has_the_price_of_its_tier(
    server: FakeServer, tokens: int, expected: float
) -> None:
    """Haiku 5.5 costs 0.1 and 0.5 per million, or 0.5 and 2.5 above 100,000 tokens."""
    start = json.loads(MESSAGE_START.split("data: ")[1])
    start["message"]["usage"] = {"input_tokens": tokens, "output_tokens": 1}
    server.reply(sse(start), *anthropic_text(0, "Hello"), *anthropic_stop())
    answer = await ask({}, "claude-haiku-5-5")
    assert answer["usage"]["cost"]["total"] == pytest.approx(expected)


async def test_settings_extend_and_override_the_built_in_table(
    settings: dict[str, Any],
) -> None:
    settings["providers"]["anthropic"] = {
        "models": [
            {"id": "claude-opus-5-6", "contextWindow": 200000},
            {
                "id": "claude-next",
                "cost": settings["providers"]["local"]["models"][0]["cost"],
            },
        ]
    }
    async with await create_agent_session(settings=settings) as session:
        assert session.model.id == "local-1"
        session.set_model("claude-opus-5-6")
        assert session.model.context_window == 200000
        assert session.model.max_tokens == 128000
        assert session.model.cost
        assert session.model.cost["output"] == 20
        session.set_model("claude-next")
        assert session.model.context_window is None
        assert session.model.cost
        assert session.model.cost["output"] == 10
        # A provider can have a model whose own ID contains a slash.
        session.set_model("local/openai/gpt")
        assert (session.model.provider, session.model.id) == ("local", "openai/gpt")


async def test_ambiguous_model_must_name_its_provider(settings: dict[str, Any]) -> None:
    settings["providers"]["other"] = settings["providers"]["local"]
    with pytest.raises(ModelNotFoundError, match="local/local-1 or other/local-1"):
        await create_agent_session(model="local-1", settings=settings)


PRICES = {"input": 1, "output": 1, "cacheRead": 1, "cacheWrite": 1}


@pytest.mark.parametrize(
    ("place", "value", "expected"),
    [
        (("providers",), [], "providers must be a JSON object"),
        (("defaultModel",), 1, "defaultModel must be text"),
        (("defaultModel",), None, "defaultModel must be too"),
        (("defaultProvider",), "typo", "default model in the settings"),
        (("providers", "local", "baseUrl"), "http://me:hunter2/@host/v1", "login"),
        (("providers", "local", "baseUrl"), "http://me:hunter2@host/v1", "login"),
        (("providers", "local", "baseUrl"), "http://host:hunter2/v1", "baseUrl"),
        (("providers", "local", "baseUrl"), "http://host:99999/v1", "baseUrl"),
        (("providers", "local", "baseUrl"), "http://host/v1?key=hunter2", "baseUrl"),
        (("providers", "local", "baseUrl"), "http:///v1", "baseUrl"),
        (("providers", "local", "models", 0, "cost", "input"), 10**400, "cost.input"),
        (("providers", "local", "models", 0, "cost", "input"), 1e300, "cost.input"),
        (("providers", "local"), {}, "providers.local.baseUrl"),
        (("providers", "local", "baseUrl"), "localhost", "http://localhost"),
        (("providers", "local", "api"), "anthropic-messages", '"openai-completions"'),
        (("providers", "local", "apiKey"), "sk-secret", "environment variable"),
        (("providers", "local", "models"), {}, "models must be a list"),
        (("providers", "local", "models", 0), {}, 'models[0] needs an "id"'),
        (("providers", "local", "models", 0, "maxTokens"), 0, "local-1: maxTokens"),
        (("providers", "local", "models", 0, "contextWindow"), "1", "contextWindow"),
        (("providers", "local", "models", 0, "cost"), {"input": 1}, "cost.output"),
        (("providers", "local", "models", 0, "cost", "input"), -1, "cost.input"),
        (("providers", "local", "models", 0, "cost", "input"), True, "cost.input"),
        (
            ("providers", "local", "models", 0, "cost", "tiers"),
            [PRICES],
            "cost.tiers[0].inputTokensAbove",
        ),
    ],
)
async def test_unusable_setting_is_named(
    settings: dict[str, Any], place: tuple[str | int, ...], value: Any, expected: str
) -> None:
    *path, last = place
    target: Any = settings
    for step in path:
        target = target[step]
    target[last] = value
    with pytest.raises(SettingsError) as error:
        await create_agent_session(settings=settings)
    assert expected in str(error.value)
    assert "sk-secret" not in str(error.value)
    assert "hunter2" not in str(error.value)


async def test_price_tiers_can_be_set(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    prices = settings["providers"]["local"]["models"][0]["cost"]
    prices["tiers"] = [PRICES | {"inputTokensAbove": n} for n in (999, 1000)]
    prices["tiers"][0]["output"] = 100
    server.reply(*openai_reply("Hello"))
    assert (await ask(settings))["usage"]["cost"]["output"] == pytest.approx(0.02)


@pytest.fixture
def settings_file(tmp_path: Path, settings: dict[str, Any]) -> Path:
    path = tmp_path / "home" / ".ppi" / "settings.json"
    path.parent.mkdir()
    path.write_text(json.dumps(settings), encoding="utf-8")
    return path


def test_command_uses_the_model_from_the_settings_or_the_option(
    server: FakeServer, settings_file: Path, tmp_path: Path
) -> None:
    # A project cannot redirect the conversation: its settings need trust.
    project = tmp_path / "project" / ".ppi" / "settings.json"
    project.parent.mkdir()
    project.write_text('{"defaultModel": "claude-haiku-5-5"}', encoding="utf-8")
    server.reply(*openai_reply("Hello"))
    server.reply(*anthropic_reply("Hi"))
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Hello\n")
    assert "is not trusted" in result.stderr
    result = run("--model", "anthropic/claude-sonnet-5-6", "-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Hi\n")
    assert [request.body["model"] for request in server.requests] == [
        *("local-1", "claude-sonnet-5-6")
    ]


def test_command_warns_that_an_unknown_model_has_no_cost(
    server: FakeServer, settings_file: Path, tmp_path: Path
) -> None:
    server.reply(*openai_reply("Hello"))
    result = run("--model", "local/new", "--usage", "-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Hello\n")
    warning, usage = result.stderr.splitlines()
    assert "local/new" in warning
    assert "recorded as zero" in warning
    assert usage == "Tokens: 1,000 input (600 cached), 200 output. Cost: unknown"
    (path,) = settings_file.parent.glob("sessions/*/*.jsonl")
    answer = saved_entries(path)[-1]["message"]
    assert answer["usage"]["totalTokens"] == 1200
    assert answer["usage"]["cost"]["total"] == 0


def test_command_shows_usage_and_cost(server: FakeServer, settings_file: Path) -> None:
    server.reply(*openai_reply("Hello"))
    result = run("--usage", "-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Hello\n")
    assert result.stderr == (
        "Tokens: 1,000 input (600 cached), 200 output. Cost: $0.0026\n"
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("{oops", "line 1"),
        ("[]", "must be a JSON object"),
        ("[" * 1_000_000, "nested too deeply"),
    ],
)
def test_command_explains_a_broken_settings_file(
    settings_file: Path, text: str, expected: str
) -> None:
    settings_file.write_text(text, encoding="utf-8")
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert str(settings_file) in result.stderr
    assert expected in result.stderr
    assert "Traceback" not in result.stderr


def test_command_explains_an_unknown_model_name() -> None:
    result = run("--model", "nonsense", "-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert "provider/model" in result.stderr


def test_missing_settings_file_is_fine() -> None:
    assert load_settings() == {}


@pytest.mark.parametrize(
    ("usage", "cached"),
    [
        ({"prompt_tokens_details": {"cached_tokens": 600}, "cached_tokens": 1}, 600),
        ({"prompt_tokens_details": {"cached_tokens": 0}, "cached_tokens": 1}, 0),
        ({"prompt_cache_hit_tokens": 600, "cached_tokens": 1}, 600),
        ({"prompt_tokens_details": None, "cached_tokens": 600}, 600),
        ({}, 0),
    ],
)
async def test_cached_tokens_are_found_where_servers_put_them(
    server: FakeServer, settings: dict[str, Any], usage: dict[str, Any], cached: int
) -> None:
    counts = {"prompt_tokens": 1000, "completion_tokens": 200, **usage}
    server.reply(
        openai_chunk({"content": "Hello"}, "stop"),
        openai_chunk(choices=[], usage=counts),
    )
    found = (await ask(settings))["usage"]
    assert (found["input"], found["cacheRead"]) == (1000 - cached, cached)


async def test_usage_inside_a_choice_counts_if_there_is_no_other(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    choice = {"index": 0, "delta": {"content": "Hello"}, "finish_reason": "stop"}
    inside = {"prompt_tokens": 10, "completion_tokens": 2}
    server.reply(openai_chunk(choices=[choice | {"usage": inside}]))
    server.reply(openai_chunk(choices=[choice | {"usage": inside}], usage=OPENAI_USAGE))
    assert (await ask(settings))["usage"]["totalTokens"] == 12
    assert (await ask(settings))["usage"]["totalTokens"] == 1200


async def test_failed_answer_keeps_the_usage_that_follows_it(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    server.reply(*openai_reply("Half", finish_reason="content_filter"))
    answer = await ask(settings)
    assert answer["stopReason"] == "error"
    assert "content_filter" in answer.get("errorMessage", "")
    assert answer["usage"]["cost"]["total"] == pytest.approx(0.00256)


@pytest.mark.parametrize(
    ("window", "prompt", "expected"),
    [
        # Pi keeps 4,096 tokens free, or 15% of the input if that leaves enough room.
        # A character counts as a quarter of a token.
        (1_000_000, 4, 200_000),
        (200_000, 400_000, 200_000 - 100_000 - 15_000),
        (110_000, 400_000, 110_000 - 100_000 - 4_096),
        (90_000, 400_000, 1),
    ],
)
async def test_output_limit_leaves_room_for_the_input(
    server: FakeServer,
    settings: dict[str, Any],
    window: int,
    prompt: int,
    expected: int,
) -> None:
    limits = {"contextWindow": window, "maxTokens": 200_000}
    settings["providers"]["local"]["models"][0] |= limits
    models = [{"id": "claude-opus-5-6"} | limits]
    settings["providers"]["anthropic"] = {"models": models}
    server.reply(*openai_reply("Hello"))
    server.reply(*anthropic_reply("Hello"))
    for model in ("local-1", "claude-opus-5-6"):
        async with await create_agent_session(
            model=model, settings=settings
        ) as session:
            await session.prompt("x" * prompt)
    sent = (
        server.requests[0].body["max_completion_tokens"],
        server.requests[1].body["max_tokens"],
    )
    # The system prompt and the tools take some of the room.
    for limit in sent:
        assert expected - 1200 <= limit <= expected


async def test_output_limit_counts_what_the_last_answer_reported(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    settings["providers"]["local"]["models"][0]["contextWindow"] = 7000
    server.reply(*openai_reply("Hello"))
    server.reply(*openai_reply("Bye"))
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("Hi")
        await session.prompt("x" * 400)
    # 1,200 tokens were reported, 100 are new and 4,096 stay free.
    limit = server.requests[1].body["max_completion_tokens"]
    assert limit == 7000 - 1200 - 100 - 4096


@pytest.mark.parametrize(
    ("provider", "path", "field"),
    [
        ("local", "", "max_completion_tokens"),
        ("deepseek", "", "max_tokens"),
        # The rule looks for the address of a service anywhere in the base URL.
        ("local", "/api.together.xyz", "max_tokens"),
        ("local", "/api.moonshot.ai", "max_tokens"),
    ],
)
async def test_output_limit_has_the_name_that_the_service_knows(
    server: FakeServer, settings: dict[str, Any], provider: str, path: str, field: str
) -> None:
    local = settings["providers"].pop("local")
    local["baseUrl"] = server.url + path
    settings["providers"][provider] = local
    server.reply(*openai_reply("Hello"))
    await ask(settings, "local-1")
    body = server.requests[0].body
    assert {name for name in body if name.startswith("max_")} == {field}


async def test_last_event_needs_no_line_break(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    server.reply(openai_chunk({"content": "Hello"}, "stop").rstrip())
    assert (await ask(settings))["stopReason"] == "stop"
    *start, stop = anthropic_reply("Hello")[:-1]
    server.reply(*start, str(stop).rstrip())
    assert (await ask({}, "claude-opus-5-6"))["stopReason"] == "stop"


async def test_unknown_line_does_not_spoil_a_stream(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    server.reply("odd\n", *openai_reply("Hello"))
    assert (await ask(settings))["stopReason"] == "stop"


async def test_only_text_is_recorded(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    server.reply(
        "data: null\n\n",
        openai_chunk({"reasoning_content": {"a": 1}, "reasoning": "Hm"}),
        openai_chunk({"reasoning": ["b"]}),
        *openai_reply("Hello"),
    )
    assert (await ask(settings))["content"] == [
        {"type": "thinking", "thinking": "Hm", "thinkingSignature": "reasoning"},
        {"type": "text", "text": "Hello"},
    ]


async def test_wrong_anthropic_address_is_named_by_its_setting(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = "<html>Welcome</html>"
    server.reply(page)
    error = (await ask({}, "claude-opus-5-6")).get("errorMessage", "")
    assert "not a stream of events" in error
    assert "ANTHROPIC_BASE_URL" in error
    monkeypatch.delenv("ANTHROPIC_BASE_URL")
    server.reply(page)
    settings = {"providers": {"anthropic": {"baseUrl": server.url}}}
    error = (await ask(settings, "claude-opus-5-6")).get("errorMessage", "")
    assert "providers.anthropic.baseUrl" in error
    assert "ANTHROPIC_BASE_URL" not in error


@pytest.mark.parametrize(
    "address", ["http://me:hunter2/@host", "http://me:hunter2@host", "host:hunter2"]
)
def test_command_refuses_an_unusable_anthropic_address(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, address: str
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", address)
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert "ANTHROPIC_BASE_URL" in result.stderr
    assert "hunter2" not in result.stderr
    assert "Traceback" not in result.stderr
    assert list((tmp_path / "home").iterdir()) == []


async def test_deeply_nested_anthropic_event_is_a_normal_error(
    server: FakeServer,
) -> None:
    server.reply("data: " + "[" * 100_000 + "\n\n")
    assert "unexpected response" in (await ask({})).get("errorMessage", "")


def test_model_option_works_with_a_bad_default(
    server: FakeServer, settings_file: Path
) -> None:
    settings_file.write_text('{"defaultModel": "typo"}', encoding="utf-8")
    server.reply(*anthropic_reply("Hello"))
    result = run("--model", "claude-opus-5-6", "-p", "Hi")
    assert (result.returncode, result.stdout, result.stderr) == (0, "Hello\n", "")
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert "default model in the settings" in result.stderr
    assert "typo" in result.stderr


def test_command_does_not_call_a_small_or_unknown_cost_zero(
    server: FakeServer, settings_file: Path
) -> None:
    small = {"prompt_tokens": 10, "completion_tokens": 1}
    answer = openai_chunk({"content": "Hello"}, "stop")
    server.reply(answer, openai_chunk(choices=[], usage=small))
    server.reply(answer)
    assert run("--usage", "-p", "Hi").stderr == (
        "Tokens: 10 input (0 cached), 1 output. Cost: less than $0.0001\n"
    )
    assert run("--usage", "-p", "Hi").stderr == (
        "Tokens and cost: unknown, because the provider did not report them.\n"
    )


CATALOG = {
    # From pi 1.11.0's catalog: context window, output limit, then the prices of input,
    # output, cache reads and cache writes, and the same above a number of tokens.
    "claude-fable-5-2": (1_000_000, 128_000, [8, 40, 0.2, 10], None),
    "claude-opus-5-6": (1_000_000, 128_000, [4, 20, 0.2, 5], None),
    "claude-opus-5-5": (1_000_000, 128_000, [4, 20, 0.2, 5], None),
    "claude-sonnet-5-6": (1_000_000, 128_000, [2, 10, 0.1, 2.5], None),
    "claude-sonnet-5-5": (1_000_000, 128_000, [2, 10, 0.1, 2.5], None),
    "claude-haiku-5-5": (
        *(1_000_000, 128_000, [0.1, 0.5, 0.01, 0.125]),
        [100_000, 0.5, 2.5, 0.05, 0.625],
    ),
    "gpt-6.3-astra": (272_000, 128_000, [8, 40, 0.4, 10], [272_000, 16, 60, 0.8, 20]),
    "gpt-6.2-sol": (272_000, 128_000, [2, 10, 0.1, 2.5], [272_000, 4, 15, 0.2, 5]),
    "gpt-6.1-terra": (
        272_000,
        128_000,
        [1, 5, 0.05, 1.25],
        [272_000, 2, 7.5, 0.1, 2.5],
    ),
    "gpt-6-luna": (
        *(272_000, 128_000, [0.1, 0.5, 0.01, 0.125]),
        [272_000, 0.2, 0.75, 0.02, 0.25],
    ),
}


@pytest.mark.parametrize("name", CATALOG)
async def test_built_in_model_matches_pis_catalog(name: str) -> None:
    async with await create_agent_session(model=name) as session:
        model = session.model
    assert model.cost
    names = ("input", "output", "cacheRead", "cacheWrite")
    tiers = [
        [tier["inputTokensAbove"], *(tier[key] for key in names)]
        for tier in model.cost.get("tiers", [])
    ]
    window, limit, prices, long = CATALOG[name]
    assert (model.context_window, model.max_tokens) == (window, limit)
    assert [model.cost[key] for key in names] == prices
    assert tiers == ([long] if long else [])


@pytest.fixture
def fruit(tmp_path: Path) -> None:
    (tmp_path / "project" / "a.txt").write_text("Apple", encoding="utf-8")
    (tmp_path / "project" / "b.txt").write_text("Banana", encoding="utf-8")


READ_A, READ_B = ('{"path": "a.txt"}', '{"path": "b.txt"}')


@pytest.mark.parametrize(
    "deltas",
    [
        pytest.param(
            [
                [openai_call("read", index=0, id="one")],
                [openai_call(None, READ_A[:9], index=0)],
                [openai_call("read", index=1, id="two")],
                [
                    openai_call(None, READ_B[:4], index=1),
                    openai_call(None, READ_A[9:], index=0),
                ],
                [openai_call(None, READ_B[4:], index=1)],
            ],
            id="split and mixed",
        ),
        pytest.param(
            [
                [
                    openai_call("read", READ_A, index=0, id="one"),
                    openai_call("read", READ_B, index=1, id="two"),
                ]
            ],
            id="whole",
        ),
        pytest.param(
            [
                [openai_call("read", READ_A[:5], id="one")],
                [openai_call(None, READ_A[5:], id="one")],
                [openai_call("read", READ_B[:5], id="two")],
                [openai_call(None, READ_B[5:])],
            ],
            id="no index",
        ),
        pytest.param(
            [
                [openai_call("read", READ_A[:5], index=0)],
                [openai_call(None, READ_A[5:], index=0, id="")],
                [openai_call("read", READ_B, index=1, id=None)],
            ],
            id="no ID",
        ),
        pytest.param(
            [[openai_call("read", READ_A), openai_call("read", READ_B)]],
            id="no ID and no index",
        ),
        pytest.param(
            [
                [openai_call("read", READ_A, index=0, id="same")],
                [openai_call("read", READ_B, index=1, id="same")],
            ],
            id="repeated ID",
        ),
        pytest.param(
            [
                [openai_call("read", READ_A, index=0, id="one")],
                [openai_call("read", READ_B, index=0, id="two")],
            ],
            id="repeated index",
        ),
        pytest.param(
            [
                [openai_call("read", index=0)],
                [openai_call(None, READ_A, index=0, id="late")],
                [openai_call("read", READ_B, index=1, id="two")],
            ],
            id="ID comes later",
        ),
        pytest.param(
            [
                [openai_call("read", json.loads(READ_A), index=0, id="one")],
                [openai_call("read", json.loads(READ_B), index=1, id="two")],
            ],
            id="arguments as an object",
        ),
        pytest.param(
            [
                [openai_call("read", READ_A, index=0)],
                [openai_call("read", READ_B, index=0)],
            ],
            id="repeated index without ID",
        ),
        pytest.param(
            [
                [openai_call("read", READ_A, index=0, id="same")],
                [openai_call("read", READ_B, index=0, id="same")],
            ],
            id="repeated index and ID",
        ),
        pytest.param(
            [
                [openai_call("read", READ_A[:5], index=0, id="one")],
                [openai_call("read", READ_B[:5], index=1, id="two")],
                [openai_call("read", READ_A[5:], index=0, id="one")],
                [openai_call("read", READ_B[5:], index=1, id="two")],
                [openai_call("read", index=1, id="two")],
            ],
            id="name in every part",
        ),
        pytest.param(
            [
                [None, openai_call("read", READ_A, index=0, id="one")],
                [openai_call("read", READ_B, index=1, id="two"), "odd"],
            ],
            id="entries that are not calls",
        ),
    ],
)
@pytest.mark.parametrize("finish_reason", ["tool_calls", "stop"])
@pytest.mark.usefixtures("fruit")
async def test_tool_calls_work_however_a_server_sends_them(
    server: FakeServer,
    settings: dict[str, Any],
    deltas: list[list[dict[str, Any]]],
    finish_reason: str,
) -> None:
    server.reply(*openai_tools(*deltas, finish_reason=finish_reason))
    # The same IDs come again in the next turn, as from a server that counts from zero.
    server.reply(*openai_tools(*deltas, finish_reason=finish_reason))
    server.reply(*openai_reply("Done"))
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("Go")
        assert session.last_assistant_text == "Done"
    calls = [
        block
        for message in session.messages
        if message["role"] == "assistant"
        for block in message["content"]
        if block["type"] == "toolCall"
    ]
    assert [call["arguments"] for call in calls] == [
        *({"path": "a.txt"}, {"path": "b.txt"}),
        *({"path": "a.txt"}, {"path": "b.txt"}),
    ]
    ids = [call["id"] for call in calls]
    assert all(ids)
    assert len(set(ids)) == 4
    # An ID that can be kept is the server's own.
    given = {
        call.get("id") for delta in deltas for call in delta if isinstance(call, dict)
    } - {None, ""}
    assert given <= set(ids)
    assert [
        (message["tool_call_id"], message["content"])
        for message in server.requests[2].body["messages"]
        if message["role"] == "tool"
    ] == list(zip(ids, ["Apple", "Banana"] * 2, strict=True))


@pytest.mark.parametrize(
    ("deltas", "expected"),
    [
        pytest.param(
            [
                openai_call("read", READ_A[:9], index=0, id="one"),
                openai_call("read", READ_A[9:], index=0, id="two"),
            ],
            [("read", {"path": "a.txt"})],
            id="new ID in each part",
        ),
        pytest.param(
            [
                openai_call("read", READ_A[:4], index=0, id="one"),
                openai_call(None, READ_A[4:9], index=1, id="one"),
                openai_call(None, READ_A[9:], index=2),
            ],
            [("read", {"path": "a.txt"})],
            id="new index in each part",
        ),
        *(
            pytest.param(
                [
                    openai_call("bash", index=i, id=a),
                    openai_call("bash", index=j, id=b),
                ],
                [("bash", {}), ("bash", {})],
                id=f"no arguments {i}{j}{a}{b}",
            )
            for i, j, a, b in [
                *((0, 1, "one", "two"), (0, 0, "one", "two"), (None, None, "", "")),
                *((0, 1, "", ""), (None, None, "one", "two")),
            ]
        ),
        pytest.param(
            [openai_call("bash", index=0), openai_call("read", READ_A, index=0)],
            [("bash", {}), ("read", {"path": "a.txt"})],
            id="another name",
        ),
    ],
)
async def test_parts_are_joined_to_the_right_call(
    server: FakeServer,
    settings: dict[str, Any],
    deltas: list[dict[str, Any]],
    expected: list[tuple[str, dict[str, str]]],
) -> None:
    server.reply(*openai_tools(*([delta] for delta in deltas)))
    server.reply(*openai_reply("Done"))
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("Go")
    answer = session.messages[2]
    assert answer["role"] == "assistant"
    assert [
        (block["name"], block["arguments"])
        for block in answer["content"]
        if block["type"] == "toolCall"
    ] == expected


@pytest.mark.parametrize("name", ["repo.read", "", "x" * 65, "bash<|channel|>é"])
async def test_tool_name_that_a_provider_may_refuse_is_changed_in_requests_only(
    server: FakeServer, settings: dict[str, Any], name: str
) -> None:
    calls = [
        openai_call(name, "{}", index=0, id="one"),
        openai_call("read", "{}", index=1, id="two"),
    ]
    server.reply(*openai_tools(calls))
    server.reply(*openai_reply("Done"))
    server.reply(*anthropic_reply("Done"))
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("Go")
        session.set_model("claude-opus-5-6")
        await session.prompt("More")
    own = server.requests[1].body["messages"][2]["tool_calls"]
    foreign = server.requests[2].body["messages"][1]["content"]
    for changed, declared in (
        [call["function"]["name"] for call in own],
        [block["name"] for block in foreign],
    ):
        assert re.fullmatch("[a-zA-Z0-9_-]{1,64}", changed)
        assert declared == "read"
    (answer,) = [
        entry["message"]
        for entry in saved_entries(session.session_file)
        if entry.get("message", {}).get("stopReason") == "toolUse"
    ]
    assert [block["name"] for block in answer["content"]] == [name, "read"]


@pytest.mark.parametrize("echo", [False, True])
async def test_id_is_unique_in_the_session_and_in_every_request(
    server: FakeServer, settings: dict[str, Any], echo: bool
) -> None:
    """Two providers and Anthropic use one ID, or the short form they were sent."""
    settings["providers"]["other"] = settings["providers"]["local"]
    long = "x" * 60
    short = "x" * 31 + "_" + hashlib.sha256(long.encode()).hexdigest()[:8]
    second = short if echo else long
    call = '{"command": "echo hi"}'
    server.reply(*openai_tools([openai_call("bash", call, index=0, id=long)]))
    server.reply(*openai_tools([openai_call("bash", call, index=0, id=second)]))
    reply = "".join(map(str, anthropic_tools(("bash", call))))
    server.reply(reply.replace("toolu_0", second))
    server.reply(*openai_reply("Done"))
    models = iter(["other/local-1", "claude-opus-5-6", "local/local-1"])
    async with await create_agent_session(
        model="local/local-1", settings=settings
    ) as session:

        def switch(event: AgentEvent) -> None:
            if event["type"] == "turn_end" and event["toolResults"]:
                session.set_model(next(models))

        session.subscribe(switch)
        await session.prompt("Go")
        assert session.last_assistant_text == "Done"
    results = [m["toolCallId"] for m in session.messages if m["role"] == "toolResult"]
    assert len(set(results)) == 3
    assert results[0] == long
    _, _, third, last = (request.body["messages"] for request in server.requests)
    used = [b["id"] for m in third for b in m["content"] if b["type"] == "tool_use"]
    assert len(set(used)) == 2
    asked = [call["id"] for m in last for call in m.get("tool_calls", [])]
    assert asked == [m["tool_call_id"] for m in last if m["role"] == "tool"]
    assert len(set(asked)) == 3


@pytest.mark.parametrize("reason", ["tool_calls", "function_call"])
def test_command_explains_a_reply_whose_calls_are_missing(
    server: FakeServer, settings_file: Path, reason: str
) -> None:
    server.reply(
        openai_chunk({"reasoning": "Hm", "function_call": {"name": "read"}}),
        openai_chunk(finish_reason=reason),
    )
    result = run("-p", "Go")
    assert result.returncode == 1
    assert "sent none in delta.tool_calls" in result.stderr


@pytest.mark.parametrize(
    ("key", "status", "part", "expected"),
    [
        (
            "ollama",
            404,
            '{"error":{"message":"ollama has no such model"}}',
            "ollama error 404: [API key] has no such model",
        ),
        (
            "ollama",
            200,
            'data: {"error":"no ollama"}\n\n',
            "ollama error: no [API key]",
        ),
        (
            "ollama",
            200,
            openai_chunk(finish_reason="ollama"),
            "ollama ended the reply with: [API key]",
        ),
        (
            "response",
            200,
            'data: {"choices": 5}\n\n',
            "ollama sent an unexpected response: TypeError",
        ),
        # What quotes the key may escape some of its characters.
        ("a\\b'c\"d", 200, "KEY_AS_REASON", "ended the reply with: [API key]"),
        ("a\\b'c\"d", 200, "KEY_IN_REPR", "[API key]"),
        ("a\\b'c\"d", 400, "KEY_IN_JSON", "[API key]"),
    ],
)
async def test_only_what_the_server_said_is_redacted(
    server: FakeServer,
    settings: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    status: int,
    part: str,
    expected: str,
) -> None:
    monkeypatch.setenv("LOCAL_KEY", key)
    settings["providers"]["ollama"] = settings["providers"].pop("local")
    part = {
        "KEY_AS_REASON": openai_chunk(finish_reason=key),
        # An error that is an object is shown as Python writes it.
        "KEY_IN_REPR": f"data: {json.dumps({'error': {'code': key}})}\n\n",
        "KEY_IN_JSON": json.dumps({"detail": key}),
    }.get(part, part)
    server.reply(part, status=status)
    error = (await ask(settings, "ollama/local-1")).get("errorMessage", "")
    assert expected in error
    assert not re.search(r"a\\+b", error)


async def test_tool_call_and_result_go_back_to_the_server(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    start, *rest = openai_tools([openai_call("bash", index=0, id="call_1")])
    server.reply(start, openai_chunk({"reasoning_content": "Hm"}), *rest)
    server.reply(*openai_reply("Done"))
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("Go")
    answer, result = session.messages[2:4]
    assert answer["role"] == "assistant"
    assert answer["stopReason"] == "toolUse"
    assert answer["content"][1] == {
        **{"type": "toolCall", "id": "call_1", "name": "bash", "arguments": {}}
    }
    assert result["role"] == "toolResult"
    assert server.requests[1].body["messages"][2:] == [
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "Hm",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": result["content"][0]["text"],
        },
    ]


@pytest.mark.parametrize(
    "arguments",
    [
        *("", "  ", '{"path": ', "[]", '"text"', '{"path": NaN}', '{"path": 1e999}'),
        *('{"path": 5}', '{"path": "a\nb"}', '{"path": "a"}{"path": "b"}'),
        '{"path": ' + "[" * 2_000 + "]" * 2_000 + "}",
        '{"path": ' + "[" * 9_985 + "]" * 9_985 + "}",
        '{"path": "\\ud800"}',
    ],
)
async def test_malformed_arguments_are_treated_as_with_anthropic(
    server: FakeServer, settings: dict[str, Any], arguments: str
) -> None:
    server.reply(*openai_tools([openai_call("read", arguments, index=0, id="one")]))
    server.reply(*openai_reply("Done"))
    server.reply(*anthropic_tools(("read", arguments)))
    server.reply(*anthropic_reply("Done"))
    outcomes: list[tuple[dict[str, Any], ToolResultMessage]] = []
    for model in ("local/local-1", "claude-opus-5-6"):
        async with await create_agent_session(
            model=model, settings=settings
        ) as session:
            await session.prompt("Go")
            assert session.last_assistant_text == "Done"
        answer, result = session.messages[2:4]
        assert answer["role"] == "assistant"
        assert result["role"] == "toolResult"
        (call,) = answer["content"]
        same = {"id": "", "toolCallId": "", "timestamp": 0, "durationMs": 0}
        outcomes.append((dict(call) | same, result | same))  # ty: ignore[invalid-argument-type]
    assert outcomes[0] == outcomes[1]
    assert outcomes[0][1]["isError"]


@pytest.mark.parametrize(
    ("ending", "stop_reason"),
    [
        ([], "error"),
        (['data: {"error":{"message":"Overloaded"}}\n\n'], "error"),
        ([openai_chunk(finish_reason="length")], "length"),
    ],
)
@pytest.mark.usefixtures("no_retries")
async def test_call_in_an_answer_that_broke_off_does_not_run(
    server: FakeServer, settings: dict[str, Any], ending: list[str], stop_reason: str
) -> None:
    call = openai_call("bash", '{"command": "touch ran"}', index=0, id="call_1")
    server.reply(openai_chunk({"tool_calls": [call]}), *ending)
    server.reply(*openai_reply("Done"))
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("Go")
        if stop_reason == "error":
            await session.prompt("Again")
        assert session.last_assistant_text == "Done"
    answer = session.messages[2]
    assert answer["role"] == "assistant"
    assert answer["stopReason"] == stop_reason
    # What did arrive is recorded.
    (block,) = answer["content"]
    assert block["type"] == "toolCall"
    assert block["arguments"] == {"command": "touch ran"}
    assert not await asyncio.to_thread(Path("ran").exists)
    sent = [m["role"] for m in server.requests[1].body["messages"][1:]]
    assert sent == (
        ["user", "user"] if stop_reason == "error" else ["user", "assistant", "tool"]
    )


@pytest.mark.parametrize(
    "id_",
    ["call_1", "functions.bash:0", "x" * 41, "x" * 65, "call|item+/=", "chatcmpl-é"],
)
async def test_conversation_with_tools_goes_on_with_another_provider(
    server: FakeServer, settings: dict[str, Any], id_: str
) -> None:
    calls = [
        openai_call("bash", '{"command": "echo one"}', index=0, id=id_),
        # Shortening or cleaning must not make two IDs the same.
        openai_call("bash", '{"command": "echo two"}', index=1, id=id_ + "."),
    ]
    server.reply(*openai_tools(calls))
    server.reply(*anthropic_tools(("bash", '{"command": "echo three"}')))
    server.reply(*openai_reply("Done"))
    async with await create_agent_session(settings=settings) as session:

        def switch(event: AgentEvent) -> None:
            if event["type"] == "turn_end" and event["toolResults"]:
                other = session.model.provider == "local"
                session.set_model("claude-opus-5-6" if other else "local-1")

        session.subscribe(switch)
        await session.prompt("Go")
        assert session.last_assistant_text == "Done"

    _, assistant, user = server.requests[1].body["messages"]
    uses = [block["id"] for block in assistant["content"]]
    assert uses == [block["tool_use_id"] for block in user["content"]]
    assert len(set(uses)) == 2
    assert all(re.fullmatch("[a-zA-Z0-9_-]{1,64}", use) for use in uses)
    assert [b["input"]["command"] for b in assistant["content"]] == [
        *("echo one", "echo two")
    ]
    assert [b["content"] for b in user["content"]] == ["one\n", "two\n"]

    _, _, *sent = server.requests[2].body["messages"]
    assert [message["role"] for message in sent] == [
        *("assistant", "tool", "tool", "assistant", "tool")
    ]
    # Its own IDs go back unchanged to the provider that gave them.
    assert [call["id"] for call in sent[0]["tool_calls"]] == [id_, id_ + "."]
    assert [message["tool_call_id"] for message in sent[1:3]] == [id_, id_ + "."]
    assert sent[3]["tool_calls"][0]["id"] == sent[4]["tool_call_id"] == "toolu_0"
    assert sent[4]["content"] == "three\n"

    recorded = [
        entry["message"]["toolCallId"]
        for entry in saved_entries(session.session_file)
        if entry["type"] == "message" and entry["message"]["role"] == "toolResult"
    ]
    assert recorded == [id_, id_ + ".", "toolu_0"]


async def test_long_id_of_another_provider_is_shortened_for_chat_completions(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    long = "toolu_" + "x" * 40
    reply = "".join(map(str, anthropic_tools(("bash", '{"command": "echo hi"}'))))
    server.reply(reply.replace("toolu_0", long))
    server.reply(*anthropic_reply("Done"))
    server.reply(*openai_reply("Done"))
    opus = "claude-opus-5-6"
    async with await create_agent_session(model=opus, settings=settings) as session:
        await session.prompt("Go")
        session.set_model("local-1")
        await session.prompt("More")
    assistant, tool = server.requests[2].body["messages"][2:4]
    # OpenAI accepts 40 characters.
    assert len(tool["tool_call_id"]) <= 40
    assert assistant["tool_calls"][0]["id"] == tool["tool_call_id"]


async def test_deepseek_always_gets_the_reasoning_field(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    settings["providers"]["deepseek"] = settings["providers"]["local"]
    server.reply(*anthropic_tools(("bash", '{"command": "echo hi"}')))
    server.reply(*anthropic_reply("Done"))
    server.reply(*openai_reply("Done"))
    opus = "claude-opus-5-6"
    async with await create_agent_session(model=opus, settings=settings) as session:
        await session.prompt("Go")
        session.set_model("deepseek/local-1")
        await session.prompt("More")
    sent = server.requests[2].body["messages"]
    fields = [m.get("reasoning_content") for m in sent if m["role"] == "assistant"]
    assert fields == ["", ""]


async def test_output_limit_counts_tools(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    settings["providers"]["local"]["models"][0]["contextWindow"] = 8000
    command = "printf %0400d 0 #" + "x" * 383
    call = openai_call("bash", json.dumps({"command": command}), index=0, id="call_1")
    # Without usage from the server, everything is estimated.
    server.reply(openai_chunk({"tool_calls": [call]}, "tool_calls"))
    server.reply(*openai_reply("Done"))
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("Go")
    first, second = (r.body["max_completion_tokens"] for r in server.requests)
    # "bash" and {"command":"..."} are 418 characters, and the output is 400.
    assert first - second == 105 + 100
    system = session.messages[0]
    assert system["role"] == "system"
    declared = json.dumps(system["toolsAdded"], separators=(",", ":"))
    prompt = len("".join(filter(None, system["sections"].values())))
    expected = 8000 - 4096 - 1 - -(-prompt // 4) - -(-len(declared) // 4)
    assert first == min(4000, expected)


async def test_aborted_reply_is_recorded_and_not_sent_again(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    # In one piece, so that the start of the call has arrived when the text has.
    parts = [
        openai_chunk({"role": "assistant", "content": "Let me"}),
        openai_chunk({"tool_calls": [openai_call("bash", '{"comm', id="call_1")]}),
    ]
    server.reply("".join(parts), Barrier())
    server.reply(*openai_reply("Fine"))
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
        answer = session.messages[-1]
        await session.prompt("Again")
        assert session.last_assistant_text == "Fine"
    assert answer["role"] == "assistant"
    assert answer["stopReason"] == "aborted"
    assert answer.get("errorMessage") == "This operation was aborted"
    said, call = answer["content"]
    assert said == {"type": "text", "text": "Let me"}
    assert call["type"] == "toolCall"
    assert '{"comm' in call.get("argumentsError", "")
    roles = [message["role"] for message in server.requests[1].body["messages"]]
    assert roles == ["system", "user", "user"]
