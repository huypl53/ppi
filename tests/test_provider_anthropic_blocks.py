"""Answers of the Anthropic API whose blocks overlap or that end too early (#50)."""

from typing import Any

from fake_server import MESSAGE_START, FakeServer, anthropic_reply, anthropic_stop, sse
from test_retry import outline
from test_sessions import read

from ppi import (
    AgentSession,
    ToolCall,
    ToolResultMessage,
    create_agent_session,
)

A = '{"command": "echo a > a.txt"}'
B = '{"command": "echo b > b.txt"}'


def start(index: int, block: dict[str, Any]) -> str:
    return sse({"type": "content_block_start", "index": index, "content_block": block})


def delta(index: int, detail: dict[str, Any]) -> str:
    return sse({"type": "content_block_delta", "index": index, "delta": detail})


def stop_block(index: int) -> str:
    return sse({"type": "content_block_stop", "index": index})


def calls(session: AgentSession) -> list[ToolCall]:
    return [
        block
        for message in session.messages
        if message["role"] == "assistant"
        for block in message["content"]
        if block["type"] == "toolCall"
    ]


def results(session: AgentSession) -> list[ToolResultMessage]:
    return [m for m in session.messages if m["role"] == "toolResult"]


async def test_deltas_of_a_block_that_continues_after_another_started_are_kept(
    server: FakeServer,
) -> None:
    """What pi does: `openBlocks` is a Map by index; each delta goes to its block."""
    server.reply(
        MESSAGE_START,
        start(0, {"type": "tool_use", "id": "toolu_0", "name": "bash", "input": {}}),
        delta(0, {"type": "input_json_delta", "partial_json": A[:14]}),
        start(1, {"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {}}),
        delta(1, {"type": "input_json_delta", "partial_json": B}),
        stop_block(1),
        delta(0, {"type": "input_json_delta", "partial_json": A[14:]}),
        stop_block(0),
        *anthropic_stop("tool_use"),
    )
    server.reply(*anthropic_reply("Done"))
    async with await create_agent_session(persist=False) as session:
        await session.prompt("Go")
        found = calls(session)
    assert [(c["id"], c["name"], c.get("arguments")) for c in found] == [
        ("toolu_0", "bash", {"command": "echo a > a.txt"}),
        ("toolu_1", "bash", {"command": "echo b > b.txt"}),
    ]
    assert not [c for c in found if "argumentsError" in c]
    assert [r["isError"] for r in results(session)] == [False, False]


async def test_text_that_continues_after_a_tool_call_is_kept(
    server: FakeServer,
) -> None:
    server.reply(
        MESSAGE_START,
        start(0, {"type": "text", "text": ""}),
        delta(0, {"type": "text_delta", "text": "Let me "}),
        start(1, {"type": "tool_use", "id": "toolu_0", "name": "bash", "input": {}}),
        delta(1, {"type": "input_json_delta", "partial_json": A}),
        stop_block(1),
        delta(0, {"type": "text_delta", "text": "run that now."}),
        stop_block(0),
        *anthropic_stop("tool_use"),
    )
    server.reply(*anthropic_reply("Done"))
    seen: list[str] = []
    async with await create_agent_session(persist=False) as session:
        session.subscribe(
            lambda e: (
                seen.append(e["assistantMessageEvent"]["delta"])
                if e["type"] == "message_update"
                else None
            )
        )
        await session.prompt("Go")
        answer = session.messages[2]
        assert answer["role"] == "assistant"
        texts = [b["text"] for b in answer["content"] if b["type"] == "text"]
    assert texts == ["Let me run that now."]
    assert seen == ["Let me ", "run that now.", "Done"]


async def test_stream_that_ends_before_message_stop_is_a_failure(
    server: FakeServer,
) -> None:
    """running.md: a dropped connection ends the answer as a failure, and it is retried."""
    server.reply(
        MESSAGE_START,
        *[
            sse(
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                }
            ),
            sse(
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "Half"},
                }
            ),
            sse({"type": "content_block_stop", "index": 0}),
        ],
        sse(
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 15},
            }
        ),
    )
    server.reply(*anthropic_reply("Fine"))
    async with await create_agent_session() as session:
        await session.prompt("Hi")
        assert session.last_assistant_text == "Fine"
        assert session.session_file
        found = read(session.session_file)[5:]
    assert outline(found) == ["error", "context_edit", "stop"]
    assert len(server.requests) == 2
    assert server.requests[0].body == server.requests[1].body
