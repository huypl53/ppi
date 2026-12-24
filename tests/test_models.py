import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fake_server import (
    MESSAGE_START,
    Barrier,
    FakeServer,
    anthropic_block,
    anthropic_reply,
    anthropic_stop,
    anthropic_text,
    openai_chunk,
    openai_reply,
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
    assert request.body == {
        "model": "local-1",
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": 4000,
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
    server.reply(*openai_reply("Hello"))
    answer = await ask(settings, "gpt-6.2-sol")
    assert (answer["provider"], answer["model"]) == ("openai", "gpt-6.2-sol")
    assert server.requests[0].headers["authorization"] == "Bearer openai-secret"
    assert server.requests[0].body["max_completion_tokens"] == 128000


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
        (200, openai_reply("", finish_reason="tool_calls"), "tool_calls"),
        (200, ["data: {oops\n\n"], "unexpected response"),
        (200, ["data: []\n\n"], "unexpected response"),
        (200, ['{"choices":[]}'], "ended before the reply"),
    ],
)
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
    assert (await ask({})).get("errorMessage", "").endswith("invalid [API key]")


async def test_unreachable_endpoint_is_named(settings: dict[str, Any]) -> None:
    settings["providers"]["local"]["baseUrl"] = "http://me:password@127.0.0.1:1/v1"
    error = (await ask(settings)).get("errorMessage", "")
    assert "The request to local failed" in error
    assert "baseUrl setting of local" in error
    assert "password" not in error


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


async def test_switch_during_an_answer_applies_to_the_next_prompt(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    barrier = Barrier()
    server.reply(*openai_reply("Hel", barrier, "lo"))
    server.reply(*anthropic_reply("Bye"))
    async with await create_agent_session(settings=settings) as session:
        prompt = asyncio.create_task(session.prompt("Hi"))
        await asyncio.to_thread(barrier.reached.wait, 5)
        session.set_model("claude-opus-5-6")
        barrier.release()
        await prompt
        await session.prompt("Leave")
    models = [m["model"] for m in session.messages if m["role"] == "assistant"]
    assert models == ["local-1", "claude-opus-5-6"]
    assert [request.path for request in server.requests] == [
        *("/v1/chat/completions", "/v1/messages")
    ]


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
        (("providers", "local"), {}, "providers.local.baseUrl"),
        (("providers", "local", "baseUrl"), "localhost", "http://localhost"),
        (("providers", "local", "api"), "openai-responses", '"openai-completions"'),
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
    assert (result.returncode, result.stdout, result.stderr) == (0, "Hello\n", "")
    result = run("--model", "anthropic/claude-sonnet-5-6", "-p", "Hi")
    assert (result.returncode, result.stdout, result.stderr) == (0, "Hi\n", "")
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
    assert usage == "Tokens: 1,000 input (600 cached), 200 output. Cost: $0.0000"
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
        ('{"defaultModel": "typo"}', "'typo' is not known"),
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
