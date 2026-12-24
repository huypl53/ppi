"""Messages that are sent while the agent works."""

import asyncio
from typing import Any

import pytest
from fake_server import (
    MESSAGE_START,
    Barrier,
    FakeServer,
    anthropic_reply,
    anthropic_text,
    anthropic_tools,
    sse,
)
from test_abort import recorded

from ppi import (
    AgentEvent,
    AgentSession,
    SessionBusyError,
    SessionClosedError,
    create_agent_session,
)


def asked(server: FakeServer, request: int) -> list[str]:
    """The texts of the user in one request."""
    return [
        block["text"]
        for message in server.requests[request].body["messages"]
        if message["role"] == "user"
        for block in message["content"]
        if block["type"] == "text"
    ]


class Asking:
    """A prompt whose first answer waits until `finish()`."""

    def __init__(self, server: FakeServer, *reply: Any) -> None:
        self.barrier = Barrier()
        self.events: list[AgentEvent] = []
        first, *rest = reply or anthropic_reply("One")
        server.reply(first, self.barrier, *rest)

    async def start(self, session: AgentSession) -> None:
        session.subscribe(self.events.append)
        self.prompt = asyncio.create_task(session.prompt("Go"))
        await asyncio.to_thread(self.barrier.reached.wait, 5)

    async def finish(self) -> None:
        self.barrier.release()
        await self.prompt

    @property
    def updates(self) -> list[tuple[list[str], list[str]]]:
        return [
            (event["steering"], event["followUp"])
            for event in self.events
            if event["type"] == "queue_update"
        ]


async def test_steering_comes_after_the_tools_and_follow_ups_at_the_end(
    server: FakeServer,
) -> None:
    asking = Asking(server, *anthropic_tools(("bash", {"command": "echo hi"})))
    for text in ("Two", "Three", "Four"):
        server.reply(*anthropic_reply(text))
    async with await create_agent_session() as session:
        await asking.start(session)
        await session.follow_up("Later")
        await session.steer("Stop that")
        await session.steer("And this")
        assert session.get_steering_messages() == ["Stop that", "And this"]
        assert session.get_follow_up_messages() == ["Later"]
        await asking.finish()
        assert not session.get_steering_messages() + session.get_follow_up_messages()
        messages = recorded(session)
    # As in pi, one message for each turn.
    assert [asked(server, number)[1:] for number in range(4)] == [
        [],
        ["Stop that"],
        ["Stop that", "And this"],
        ["Stop that", "And this", "Later"],
    ]
    assert [message["role"] for message in messages] == [
        *("user", "assistant", "toolResult"),
        *("user", "assistant") * 3,
    ]
    assert asking.updates == [
        ([], ["Later"]),
        (["Stop that"], ["Later"]),
        (["Stop that", "And this"], ["Later"]),
        (["And this"], ["Later"]),
        ([], ["Later"]),
        ([], []),
    ]
    # It is one run, and a message leaves the queue before it appears.
    kinds = [event["type"] for event in asking.events]
    assert (kinds.count("agent_start"), kinds.count("agent_settled")) == (1, 1)
    last = len(kinds) - 1 - kinds[::-1].index("queue_update")
    assert kinds[last - 1 : last + 4] == [
        *("turn_end", "queue_update", "turn_start", "message_start", "message_end")
    ]


async def test_prompt_can_queue_while_the_agent_works(server: FakeServer) -> None:
    asking = Asking(server)
    server.reply(*anthropic_reply("Two"))
    server.reply(*anthropic_reply("Three"))
    async with await create_agent_session() as session:
        await asking.start(session)
        with pytest.raises(SessionBusyError, match="streaming_behavior"):
            await session.prompt("No")
        await session.prompt("Then", streaming_behavior="followUp")
        await session.prompt("Now", streaming_behavior="steer")
        assert session.get_steering_messages() == ["Now"]
        assert session.get_follow_up_messages() == ["Then"]
        await asking.finish()
    assert asked(server, 2) == ["Go", "Now", "Then"]


async def test_prompt_with_a_behavior_starts_an_idle_agent(server: FakeServer) -> None:
    server.reply(*anthropic_reply("One"))
    async with await create_agent_session() as session:
        await session.prompt("Go", streaming_behavior="steer")
        assert session.last_assistant_text == "One"


async def test_abort_keeps_the_queue_for_the_next_prompt(server: FakeServer) -> None:
    asking = Asking(server)
    server.reply(*anthropic_reply("Two"))
    server.reply(*anthropic_reply("Three"))
    async with await create_agent_session() as session:
        await asking.start(session)
        await session.steer("Now")
        await session.follow_up("Later")
        await session.abort()
        await asking.prompt
        assert len(server.requests) == 1
        assert session.get_steering_messages() == ["Now"]
        assert session.get_follow_up_messages() == ["Later"]
        await session.prompt("Again")
        recorded(session)
    assert asked(server, 1) == ["Go", "Again", "Now"]
    assert asked(server, 2) == ["Go", "Again", "Now", "Later"]


async def test_cleared_messages_are_returned_and_not_sent(server: FakeServer) -> None:
    asking = Asking(server)
    async with await create_agent_session() as session:
        await asking.start(session)
        await session.steer("Now")
        await session.follow_up("Later")
        assert session.clear_queue() == {"steering": ["Now"], "followUp": ["Later"]}
        assert not session.get_steering_messages() + session.get_follow_up_messages()
        await asking.finish()
        assert session.clear_queue() == {"steering": [], "followUp": []}
    assert len(server.requests) == 1
    assert asking.updates[-1] == ([], [])


async def test_failed_answer_does_not_hold_the_queue_up(server: FakeServer) -> None:
    error = {"type": "authentication_error", "message": "No"}
    parts = [MESSAGE_START, *anthropic_text(0, "Hel")]
    asking = Asking(server, *parts, sse({"type": "error", "error": error}))
    server.reply(*anthropic_reply("Two"))
    async with await create_agent_session() as session:
        await asking.start(session)
        await session.follow_up("Later")
        await asking.finish()
        assert session.last_assistant_text == "Two"
    assert asked(server, 1) == ["Go", "Later"]
    # As in pi, the agent starts again, and settles once.
    kinds = [event["type"] for event in asking.events]
    assert (kinds.count("agent_start"), kinds.count("agent_settled")) == (2, 1)
    ends = [event for event in asking.events if event["type"] == "agent_end"]
    assert [len(end["messages"]) for end in ends] == [3, 2]


async def test_message_queued_when_the_agent_ends_is_still_sent(
    server: FakeServer,
) -> None:
    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))
    queued: list[asyncio.Task[None]] = []

    async with await create_agent_session() as session:

        def listener(event: AgentEvent) -> None:
            if event["type"] == "agent_end" and not queued:
                # Runs at once, up to its first wait.
                queued.append(
                    asyncio.eager_task_factory(
                        asyncio.get_running_loop(), session.steer("Wait")
                    )
                )

        session.subscribe(listener)
        await session.prompt("Go")
        assert session.last_assistant_text == "Two"
    assert asked(server, 1) == ["Go", "Wait"]


async def test_closed_session_takes_no_messages() -> None:
    session = await create_agent_session()
    await session.close()
    for send in (session.steer, session.follow_up):
        with pytest.raises(SessionClosedError):
            await send("Hi")
