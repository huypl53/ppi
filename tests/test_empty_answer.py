"""An answer that ends normally, but has neither text nor a tool call, is a failure."""

import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from fake_server import (
    MESSAGE_START,
    Barrier,
    FakeServer,
    anthropic_block,
    anthropic_stop,
    anthropic_text,
    anthropic_tools,
    openai_call,
    openai_chunk,
    openai_reply,
    openai_tools,
    responses_call,
    responses_end,
    responses_item,
    responses_message,
    responses_reasoning,
    responses_start,
)
from test_cli import run
from test_interactive import opened
from test_retry import check_edits, entries, outline
from test_sessions import read

from ppi import (
    AgentEvent,
    ExtensionAPI,
    StreamEvent,
    StreamRequest,
    create_agent_session,
)

type Parts = list[str | Barrier]

PLAN = "I will design it."
REASON = "ended the answer without text or a tool call"
NOTE = "Your last answer arrived with neither text nor a tool call"


def anthropic(thinking: str, text: str, command: str) -> Parts:
    parts: Parts = [MESSAGE_START]
    if thinking:
        parts += anthropic_block(
            0,
            {"type": "thinking", "thinking": "", "signature": ""},
            {"type": "thinking_delta", "thinking": thinking},
            {"type": "signature_delta", "signature": "signed"},
        )
    if text:
        parts += anthropic_text(1, text)
    if command:
        return [*parts, *anthropic_tools(("bash", {"command": command}))[1:]]
    return [*parts, *anthropic_stop()]


def chat(thinking: str, text: str, command: str) -> Parts:
    parts: Parts = []
    if thinking:
        parts.append(openai_chunk({"reasoning_content": thinking}))
    if command:
        call = openai_call("bash", json.dumps({"command": command}), index=0, id="c")
        return [*parts, *openai_tools([call])]
    return [*parts, *openai_reply(*filter(None, [text]))]


def responses(thinking: str, text: str, command: str) -> Parts:
    items: list[dict[str, Any]] = []
    if thinking:
        items.append(responses_reasoning("rs_1", thinking))
    if text:
        items.append(responses_message("msg_1", text))
    if command:
        arguments = json.dumps({"command": command})
        items.append(responses_call("fc_1", "call_1", "bash", arguments))
    parts = [part for i, item in enumerate(items) for part in responses_item(i, item)]
    return [responses_start(), *parts, responses_end()]


@dataclass
class Api:
    model: str
    build: Callable[[str, str, str], Parts]

    def answer(self, *, thinking: str = "", text: str = "", command: str = "") -> Parts:
        return self.build(thinking, text, command)


CHAT = Api("local/local-1", chat)
EVERY_API = pytest.mark.parametrize(
    "api",
    [
        Api("anthropic/claude-opus-5-6", anthropic),
        CHAT,
        Api("openai/gpt-6-luna", responses),
    ],
    ids=["anthropic", "chat", "responses"],
)


@pytest.fixture
def settings(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> dict[str, Any]:
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-key")
    providers = {name: {"baseUrl": f"{server.url}/v1"} for name in ("local", "openai")}
    folder = tmp_path / "home" / ".ppi"
    folder.mkdir()
    found = {"providers": providers}
    (folder / "settings.json").write_text(json.dumps(found), encoding="utf-8")
    return found


@EVERY_API
@pytest.mark.parametrize(
    "empty", [{"thinking": PLAN}, {}, {"thinking": PLAN, "text": " \n"}], ids=str
)
async def test_request_is_sent_again_with_a_message_for_the_model(
    server: FakeServer, settings: dict[str, Any], api: Api, empty: dict[str, str]
) -> None:
    server.reply(*api.answer(**empty))
    server.reply(*api.answer(**empty))
    server.reply(*api.answer(text="Fine"))
    events: list[AgentEvent] = []
    async with await create_agent_session(
        model=api.model, settings=settings
    ) as session:
        session.subscribe(events.append)
        await session.prompt("Hi")
        assert session.last_assistant_text == "Fine"
        roles = [message["role"] for message in session.messages]
        assert roles == ["system", "user", "custom", "assistant"]
        found = entries(session)
    first, second, third = (json.dumps(request.body) for request in server.requests)
    assert NOTE not in first
    # Once, however many such answers there are.
    assert second.count(NOTE) == 1
    assert third == second
    assert PLAN not in second
    assert outline(found) == [
        *("error", "context_edit", "custom_message"),
        *("error", "context_edit", "stop"),
    ]
    check_edits(found)
    failed = found[0]["message"]
    assert REASON in failed["errorMessage"]
    thoughts = [b["thinking"] for b in failed["content"] if b["type"] == "thinking"]
    assert thoughts == ([PLAN] if "thinking" in empty else [])
    assert [e for e in events if e["type"] == "auto_retry_end"] == [
        {"type": "auto_retry_end", "success": True, "attempt": 2}
    ]


@EVERY_API
async def test_run_fails_after_the_last_retry_and_the_next_prompt_works(
    server: FakeServer, settings: dict[str, Any], api: Api
) -> None:
    for _ in range(4):
        server.reply(*api.answer(thinking=PLAN))
    server.reply(*api.answer(text="Fine"))
    async with await create_agent_session(
        model=api.model, settings=settings
    ) as session:
        await session.prompt("Hi")
        assert len(server.requests) == 4
        last = entries(session)[-1]["message"]
        assert last["stopReason"] == "error"
        assert "Continue the session with another prompt." in last["errorMessage"]
        await session.prompt("Again")
        assert session.last_assistant_text == "Fine"
    assert PLAN not in json.dumps(server.requests[-1].body)


async def test_lost_tool_call_is_an_empty_answer_too(server: FakeServer) -> None:
    server.reply(MESSAGE_START, *anthropic_stop("tool_use"))
    server.reply(*anthropic("", "Fine", ""))
    async with await create_agent_session() as session:
        await session.prompt("Hi")
        assert session.last_assistant_text == "Fine"


async def test_extension_can_end_an_answer_that_has_nothing() -> None:
    async def stream(_: StreamRequest) -> AsyncGenerator[StreamEvent]:
        yield {"type": "thinking_delta", "delta": PLAN}
        yield {"type": "done", "reason": "stop"}

    def extension(pi: ExtensionAPI) -> None:
        config: Any = {"api": "acme-chat", "models": [{"id": "one"}]}
        pi.register_provider("acme", config, stream_simple=stream)

    async with await create_agent_session(
        model="acme/one", extensions=[extension]
    ) as session:
        await session.prompt("Hi")
        assert outline(entries(session)) == ["stop"]


@pytest.mark.parametrize("mode", [["-p"], ["--mode", "json"]], ids=["text", "json"])
@pytest.mark.usefixtures("settings")
def test_command_fails_with_the_reason(
    server: FakeServer, tmp_path: Path, mode: list[str]
) -> None:
    for _ in range(4):
        server.reply(*CHAT.answer(thinking=PLAN))
    result = run(*mode, "--model", CHAT.model, "Hi")
    assert result.returncode == 1
    assert REASON in result.stderr.splitlines()[-1]
    if mode == ["-p"]:
        assert result.stdout == ""
    (path,) = (tmp_path / "home" / ".ppi" / "sessions").rglob("*.jsonl")
    assert outline(read(path)[5:]) == [
        *("error", "context_edit", "custom_message"),
        *["error", "context_edit"] * 2,
        "error",
    ]


def test_conversation_shows_the_reason_and_goes_on(server: FakeServer) -> None:
    for _ in range(4):
        server.reply(*anthropic(PLAN, "", ""))
    server.reply(*anthropic("", "Fine", ""))
    with opened() as window:
        window.send("Go")
        window.wait("Continue the session with another prompt.", 20)
        assert REASON in " ".join(window.wait_until_idle().split())
        window.send("Again")
        window.wait("Fine")


@EVERY_API
async def test_tool_does_not_run_again(
    server: FakeServer, settings: dict[str, Any], api: Api
) -> None:
    server.reply(*api.answer(thinking=PLAN, command="echo x >> ran"))
    server.reply(*api.answer(thinking=PLAN))
    server.reply(*api.answer(text="Fine"))
    async with await create_agent_session(
        model=api.model, settings=settings
    ) as session:
        await session.prompt("Hi")
        assert session.last_assistant_text == "Fine"
        assert outline(entries(session)) == [
            *("toolUse", "toolResult", "error", "context_edit"),
            *("custom_message", "stop"),
        ]
    assert await asyncio.to_thread(Path("ran").read_text, "utf-8") == "x\n"


@EVERY_API
async def test_thinking_and_then_text_is_complete(
    server: FakeServer, settings: dict[str, Any], api: Api
) -> None:
    server.reply(*api.answer(thinking=PLAN, text="Fine"))
    async with await create_agent_session(
        model=api.model, settings=settings
    ) as session:
        await session.prompt("Hi")
        assert outline(entries(session)) == ["stop"]
    assert len(server.requests) == 1


@EVERY_API
async def test_interrupt_while_thinking_is_no_empty_answer(
    server: FakeServer, settings: dict[str, Any], api: Api
) -> None:
    barrier = Barrier()
    *parts, end = api.answer(thinking=PLAN)
    server.reply(*parts[:-2], barrier, *parts[-2:], end)
    async with await create_agent_session(
        model=api.model, settings=settings
    ) as session:
        prompt = asyncio.create_task(session.prompt("Hi"))
        assert await asyncio.to_thread(barrier.reached.wait, 5)
        await session.abort()
        await prompt
        assert outline(entries(session)) == ["aborted"]
    assert len(server.requests) == 1
