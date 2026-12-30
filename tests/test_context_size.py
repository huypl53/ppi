"""What a `context` handler takes out of the next request still counts (#93).

The output limit of the request and the decision to compact look at the size of the
request that is really sent, and not only at what the provider counted for the last
answer. All numbers are for a window of 64,000 tokens, maxTokens 16,000 and a compaction
point of 47,616, where pi keeps its 16,384 in reserve.
"""

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from fake_server import (
    MESSAGE_START,
    FakeServer,
    anthropic_block,
    anthropic_reply,
    anthropic_stop,
    anthropic_text,
    openai_chunk,
    openai_reply,
    responses_message,
    responses_reply,
    sse,
)
from test_abort import stop
from test_compaction import compactions, opened
from test_resume import USAGE, answer, text, user, write

from ppi import AgentSession, ExtensionAPI, ExtensionContext, import_session

type Handler = Callable[[Any, ExtensionContext], Any]
"""A `context` handler: it may change the event in place, or return other messages."""

PRICES = {"input": 1, "output": 1, "cacheRead": 0, "cacheWrite": 0}
WINDOW = {"contextWindow": 64_000, "maxTokens": 16_000, "cost": PRICES}
ANTHROPIC = "anthropic/claude-opus-5-6"
LONG = "y" * 38_000
"""About 9,500 tokens."""
BULK = "x" * 40_000
"""About 10,000 tokens: with it, a conversation is long enough to be compacted."""


def settings() -> dict[str, Any]:
    return {
        "providers": {"anthropic": {"models": [{"id": "claude-opus-5-6", **WINDOW}]}},
        # So that two turns of 10,000 tokens are long enough to be compacted.
        "compaction": {"keepRecentTokens": 10_000},
    }


@dataclass
class Api:
    """One provider API, with its model, its replies and the field of its output limit."""

    model: str
    plain: Callable[[str], list[Any]]
    counted: Callable[[int, str], list[Any]]
    field: str
    key: str
    provider: str

    def settings(self, server: FakeServer) -> dict[str, Any]:
        model = {"id": self.model.split("/")[1], **WINDOW}
        return {
            "providers": {
                self.provider: {
                    "baseUrl": f"{server.url}/v1",
                    "apiKey": f"${self.key}",
                    "models": [model],
                }
            }
        }


def responses_plain(*parts: str) -> list[Any]:
    return responses_reply(
        *(responses_message(f"msg_{n}", part) for n, part in enumerate(parts))
    )


def counted(tokens: int, reply: list[Any]) -> list[Any]:
    """The Anthropic answer, after which the provider counts `tokens` in the
    conversation. 3 were written to the cache, 2 read from it, 15 are the output."""
    count = '"input_tokens": 25'
    start = reply[0]
    assert isinstance(start, str) and count in start
    return [start.replace(count, f'"input_tokens": {tokens - 20}'), *reply[1:]]


def anthropic_counted(tokens: int, *parts: str) -> list[Any]:
    return counted(tokens, anthropic_reply(*parts))


def chat_counted(tokens: int, *parts: str) -> list[Any]:
    reply = openai_reply(*parts)
    usage = {
        "prompt_tokens": tokens - 200,
        "completion_tokens": 200,
        "total_tokens": tokens,
    }
    return [*reply[:-2], openai_chunk(choices=[], usage=usage), reply[-1]]


def responses_counted(tokens: int, *parts: str) -> list[Any]:
    items = [responses_message(f"msg_{n}", part) for n, part in enumerate(parts)]
    reply = responses_reply(*items)
    usage = {"input_tokens": tokens - 200, "output_tokens": 200, "total_tokens": tokens}
    end = sse(
        {
            "type": "response.completed",
            "response": {"id": "resp_1", "status": "completed", "usage": usage},
        }
    )
    return [*reply[:-1], end]


APIS = [
    Api(
        ANTHROPIC,
        anthropic_reply,
        anthropic_counted,
        "max_tokens",
        "ANTHROPIC_API_KEY",
        "anthropic",
    ),
    Api(
        "local/local-1",
        openai_reply,
        chat_counted,
        "max_completion_tokens",
        "OPENAI_API_KEY",
        "local",
    ),
    Api(
        "openai/gpt-6-luna",
        responses_plain,
        responses_counted,
        "max_output_tokens",
        "OPENAI_API_KEY",
        "openai",
    ),
]
EVERY_API = pytest.mark.parametrize("api", APIS, ids=["anthropic", "chat", "responses"])


def loading(*handlers: Handler) -> Callable[[ExtensionAPI], None]:
    def extension(pi: ExtensionAPI) -> None:
        for handler in handlers:
            pi.on("context")(handler)

    return extension


def without_thinking(event: Any, ctx: ExtensionContext) -> dict[str, Any]:
    """The handler of the issue: old reasoning is not sent again."""
    del ctx
    for message in event["messages"][:-2]:
        if message["role"] == "assistant":
            message["content"] = [
                b for b in message["content"] if b["type"] != "thinking"
            ]
    return {"messages": event["messages"]}


def thinking(*parts: str) -> list[Any]:
    """An Anthropic answer that thinks first."""
    return [
        MESSAGE_START,
        *anthropic_block(
            1,
            {"type": "thinking", "thinking": ""},
            {"type": "thinking_delta", "thinking": LONG},
            {"type": "signature_delta", "signature": "signed"},
        ),
        *anthropic_text(0, *parts),
        *anthropic_stop(),
    ]


def anthropic_thinking(tokens: int, *parts: str) -> list[Any]:
    return counted(tokens, thinking(*parts))


def audit(session: AgentSession, kind: str) -> list[dict[str, Any]]:
    assert session.session_file
    found = []
    for line in session.session_file.read_text(encoding="utf-8").splitlines()[1:]:
        entry = json.loads(line)
        if entry.get("customType") == "ppi.audit" and entry["data"]["kind"] == kind:
            found.append(entry["data"])
    return found


def limits(server: FakeServer, field: str) -> list[Any]:
    return [request.body.get(field) for request in server.requests]


def sent(request: Any) -> str:
    return json.dumps(request.body.get("messages", request.body.get("input")))


# 1. The example of the issue.


@EVERY_API
async def test_the_example_gets_the_full_limit_and_no_compaction(
    server: FakeServer, api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last answer counted 50,000 tokens, with 9,500 of the answer before it that the
    handler takes out now: the next request has all of 16,000, and nothing is compacted."""
    monkeypatch.setenv(api.key, "dummy-key")

    def old_text(event: Any, ctx: ExtensionContext) -> dict[str, Any]:
        del ctx
        for message in event["messages"][:-2]:
            if message["role"] == "assistant":
                message["content"] = [{"type": "text", "text": ""}]
        return {"messages": event["messages"]}

    server.reply(*api.counted(20_000, LONG))
    server.reply(*api.counted(50_000, "Two"))
    server.reply(*api.plain("Three"))
    async with await opened(
        model=api.model, extensions=[loading(old_text)], settings=api.settings(server)
    ) as session:
        await session.prompt("First")
        await session.prompt("Second")
        assert session.messages[-1].get("usage", {}).get("totalTokens") == 50_000
        await session.prompt("Third")
        assert session.last_assistant_text == "Three"
        assert not compactions(session)
    assert LONG not in sent(server.requests[2])
    assert limits(server, api.field) == [16_000, 16_000, 16_000]


async def test_the_handler_of_the_issue_is_enough(server: FakeServer) -> None:
    """With the handler as the issue wrote it, and reasoning of Anthropic."""
    server.reply(*anthropic_thinking(20_000, "One"))
    server.reply(*anthropic_counted(50_000, "Two"))
    server.reply(*anthropic_reply("Three"))
    async with await opened(
        model=ANTHROPIC, extensions=[loading(without_thinking)], settings=settings()
    ) as session:
        await session.prompt("First")
        await session.prompt("Second")
        await session.prompt("Third")
        assert not compactions(session)
    messages = server.requests[2].body["messages"]
    assert [block["type"] for block in messages[1]["content"]] == ["text"]
    assert server.requests[2].body["max_tokens"] == 16_000


# 2. The same removal at every request is not corrected twice.


async def test_the_same_removal_at_every_request_is_not_corrected_twice(
    server: FakeServer,
) -> None:
    """Every answer thinks, and the handler never sends reasoning back. The real size
    is past the point at the fourth request only, and there it compacts."""
    bulk = "x" * 52_000
    """About 13,000 tokens: the requests have 13,000, 26,000, 39,000 and 52,000."""

    def never_thinking(event: Any, ctx: ExtensionContext) -> dict[str, Any]:
        del ctx
        for message in event["messages"]:
            if message["role"] == "assistant":
                message["content"] = [
                    b for b in message["content"] if b["type"] != "thinking"
                ]
        return {"messages": event["messages"]}

    for number in range(1, 5):
        # What was sent, with the output of the answer.
        server.reply(*anthropic_thinking(13_000 * number + 9_500, "Sure"))
    server.reply(*anthropic_reply("Summary"))
    async with await opened(
        model=ANTHROPIC, extensions=[loading(never_thinking)], settings=settings()
    ) as session:
        for number in range(1, 5):
            await session.prompt(f"{number} {bulk}")
            assert len(compactions(session)) == (1 if number == 4 else 0), number
    # Three answers, then the summary of the fourth prompt and its request.
    found = limits(server, "max_tokens")
    assert found[:3] == [16_000, 16_000, 16_000]
    assert found[4:] == [16_000]
    assert "thinking" not in sent(server.requests[2])


# 3. A handler that adds content lowers the limit.


@EVERY_API
async def test_a_handler_that_adds_lowers_the_limit(
    server: FakeServer, api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(api.key, "dummy-key")
    server.reply(*api.counted(36_000, "One"))
    server.reply(*api.plain("Two"))

    def adds(event: Any, ctx: ExtensionContext) -> dict[str, Any]:
        del ctx
        for message in event["messages"][:-2]:
            if message["role"] == "user":
                message["content"] = [
                    *message["content"],
                    {"type": "text", "text": LONG},
                ]
        return {"messages": event["messages"]}

    async with await opened(
        model=api.model, extensions=[loading(adds)], settings=api.settings(server)
    ) as session:
        await session.prompt("First")
        await session.prompt("Second")
        assert not compactions(session)
    # The first message gets 9,500 that the count of the provider never saw: with
    # 36,000 that is 64,000 without them and 4,096, as pi leaves the room then.
    (first, second) = limits(server, api.field)
    assert first == 16_000
    assert second is not None and 14_000 <= second <= 15_000, second


# 4. Too little to matter: it still compacts, and the ask is not recorded.


async def test_a_little_removal_still_compacts_and_the_ask_leaves_no_audit(
    server: FakeServer,
) -> None:
    calls = 0

    def shorter(event: Any, ctx: ExtensionContext) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        del ctx
        for message in event["messages"]:
            if message["role"] == "user":
                message["content"][0]["text"] = message["content"][0]["text"][:-2]
        return {"messages": event["messages"]}

    server.reply(*anthropic_counted(10_000, "One"))
    server.reply(*anthropic_counted(50_000, "Two"))
    server.reply(*anthropic_reply("Summary"))
    server.reply(*anthropic_reply("Three"))
    async with await opened(
        model=ANTHROPIC, extensions=[loading(shorter)], settings=settings()
    ) as session:
        await session.prompt("x" * 14 + BULK)
        assert (calls, len(server.requests)) == (1, 1)
        await session.prompt("y" * 14 + BULK)
        # The request, and the question what the handlers would send.
        assert (calls, len(compactions(session))) == (3, 1)
        await session.prompt("z" * 14 + BULK)
        assert session.last_assistant_text == "Three"
        assert calls == 4
    # Every call but the one that only asked changed what was sent.
    assert len(audit(session, "context_changed")) == calls - 1
    # Two requests, the summary, and the request after it, with the shortened text.
    assert len(server.requests) == 4
    texts = [
        block["text"]
        for message in server.requests[3].body["messages"]
        if message["role"] == "user"
        for block in message["content"]
    ]
    assert texts[-1] == "z" * 14 + BULK[:-2]


# 5. The workaround of the issue does no harm.


@pytest.mark.parametrize("workaround", [False, True])
async def test_lowering_the_usage_by_hand_gets_the_same_limit(
    server: FakeServer, workaround: bool
) -> None:
    def handler(event: Any, ctx: ExtensionContext) -> dict[str, Any]:
        messages = without_thinking(event, ctx)["messages"]
        if workaround:
            for message in reversed(messages):
                if message["role"] == "assistant":
                    message["usage"] = {**message["usage"], "totalTokens": 40_500}
                    break
        return {"messages": messages}

    server.reply(*anthropic_thinking(20_000, "One"))
    server.reply(*anthropic_counted(50_000, "Two"))
    server.reply(*anthropic_reply("Three"))
    async with await opened(
        model=ANTHROPIC, extensions=[loading(handler)], settings=settings()
    ) as session:
        await session.prompt("First")
        await session.prompt("Second")
        await session.prompt("Third")
        assert not compactions(session)
    assert server.requests[2].body["max_tokens"] == 16_000


# 6. A continued session, a retry, a compaction and then another request, and an abort.


async def test_a_continued_session_is_judged_as_before_once(
    server: FakeServer, tmp_path: Path
) -> None:
    """What the handlers took out before is not known, so the first request is judged
    as before the change: it compacts, although the request would be short enough. The
    answers that follow were counted by this process, so from there it is right."""
    path = import_session(
        write(
            tmp_path / "long.jsonl",
            user([text(f"First {BULK}")]),
            answer(text("One")),
            user([text(f"Second {BULK}")]),
            answer(
                {"type": "thinking", "thinking": LONG, "signature": "s"}, text("Two")
            ),
            user([text(f"Third {BULK}")]),
            answer(text("Three"), usage={**USAGE, "totalTokens": 50_000}),
        )
    )
    server.reply(*anthropic_reply("Summary"))
    server.reply(*anthropic_counted(30_000, "Four"))
    server.reply(*anthropic_thinking(20_000, "Five"))
    server.reply(*anthropic_reply("Six"))
    server.reply(*anthropic_reply("Seven"))
    async with await opened(
        path,
        model=ANTHROPIC,
        extensions=[loading(without_thinking)],
        settings=settings(),
    ) as session:
        await session.prompt("Fourth")
        assert len(compactions(session)) == 1
        answers = {"Fifth": "Five", "Sixth": "Six", "Seventh": "Seven"}
        for said, answered in answers.items():
            await session.prompt(said)
            assert session.last_assistant_text == answered
        assert len(compactions(session)) == 1
    # The summary, then four requests with room for all of 16,000, the last without
    # the reasoning of the answer before it.
    assert limits(server, "max_tokens")[1:] == [16_000] * 4
    assert "thinking" not in sent(server.requests[-1])


async def test_a_retry_keeps_the_correction(server: FakeServer) -> None:
    server.reply(*anthropic_thinking(20_000, "One"))
    server.reply(*anthropic_counted(50_000, "Two"))
    server.reply(
        json.dumps({"error": {"message": "Slow down"}}),
        status=429,
        content_type="application/json",
    )
    server.reply(*anthropic_reply("Three"))
    async with await opened(
        model=ANTHROPIC, extensions=[loading(without_thinking)], settings=settings()
    ) as session:
        await session.prompt("First")
        await session.prompt("Second")
        await session.prompt("Third")
        assert session.last_assistant_text == "Three"
        assert not compactions(session)
    # The request that failed, and the one that was sent again, both with the room.
    assert limits(server, "max_tokens") == [16_000, 16_000, 16_000, 16_000]


async def test_after_a_compaction_the_next_request_is_sized_right(
    server: FakeServer,
) -> None:
    """After the summary no count of the provider is left, so the request is estimated,
    without what the handlers take out of it."""
    server.reply(*anthropic_counted(10_000, "One"))
    server.reply(*anthropic_counted(50_000, "Two"))
    server.reply(*anthropic_reply("Summary"))
    server.reply(*anthropic_thinking(20_000, "Three"))
    server.reply(*anthropic_reply("Four"))
    server.reply(*anthropic_reply("Five"))
    async with await opened(
        model=ANTHROPIC, extensions=[loading(without_thinking)], settings=settings()
    ) as session:
        await session.prompt(f"First {BULK}")
        await session.prompt(f"Second {BULK}")
        # 50,000, and the handlers had nothing to take out: compacted as before.
        assert len(compactions(session)) == 1
        answers = {"Third": "Three", "Fourth": "Four", "Fifth": "Five"}
        for said, answered in answers.items():
            await session.prompt(said)
            assert session.last_assistant_text == answered
        assert len(compactions(session)) == 1
    # The request after the summary, and the one with the reasoning taken out.
    assert limits(server, "max_tokens")[-2:] == [16_000, 16_000]
    assert "thinking" not in sent(server.requests[-1])


async def test_an_abort_while_the_handlers_are_asked_changes_nothing(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ppi._session.GRACE_SECONDS", 0.1)
    calls = 0
    asking = asyncio.Event()

    async def hangs_once(event: Any, ctx: ExtensionContext) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 3:
            # The question what the handlers would send, after the second answer.
            asking.set()
            await asyncio.Event().wait()
        else:
            event["messages"][-1]["content"][0]["text"] += "!"
        return {"messages": event["messages"]}

    server.reply(*anthropic_counted(10_000, "One"))
    server.reply(*anthropic_counted(50_000, "Two"))
    server.reply(*anthropic_reply("Summary"))
    server.reply(*anthropic_reply("Three"))
    async with await opened(
        model=ANTHROPIC, extensions=[loading(hangs_once)], settings=settings()
    ) as session:
        await session.prompt(f"First {BULK}")
        prompt = asyncio.create_task(session.prompt(f"Second {BULK}"))
        await asyncio.wait_for(asking.wait(), 5)
        await stop(session, prompt, "abort")
        assert not compactions(session)
        # The two requests changed what was sent, the question did not.
        assert len(audit(session, "context_changed")) == 2
        assert calls == 3
        assert len(server.requests) == 2
        # The next prompt asks again, and this time the handlers answer.
        await session.prompt("Third")
        assert session.last_assistant_text == "Three"
        assert len(compactions(session)) == 1
        # Five calls: two questions that changed nothing, and three requests.
        assert calls == 5
        assert len(audit(session, "context_changed")) == 3


# 7. Without handlers, the requests are the same as before.


@pytest.mark.parametrize(
    "handlers", [(), (lambda event, ctx: None,)], ids=["none", "nothing"]
)
async def test_without_a_handler_the_requests_are_as_before(
    server: FakeServer, handlers: tuple[Handler, ...]
) -> None:
    """pi's rule for the output limit, with nothing corrected, and a compaction as before
    once the count of the provider is past the point."""
    found = []
    for tokens in (44_000, 45_000):
        server.reply(*anthropic_counted(tokens, "One"))
        server.reply(*anthropic_reply("Two"))
        async with await opened(
            model=ANTHROPIC, extensions=[loading(*handlers)], settings=settings()
        ) as session:
            await session.prompt("First")
            await session.prompt("Second")
            assert not compactions(session)
        found += [limits(server, "max_tokens")[1]]
        server.requests.clear()
    (with_44k, with_45k) = found
    # 1,000 more tokens leave 1,000 less: pi's formula, with 4,096 kept free.
    assert with_44k - with_45k == 1_000
    assert with_45k < with_44k < 16_000
    server.reply(*anthropic_counted(10_000, "One"))
    server.reply(*anthropic_counted(50_000, "Two"))
    server.reply(*anthropic_reply("Summary"))
    async with await opened(
        model=ANTHROPIC, extensions=[loading(*handlers)], settings=settings()
    ) as session:
        await session.prompt(f"First {BULK}")
        await session.prompt(f"Second {BULK}")
        assert len(compactions(session)) == 1
    assert len(server.requests) == 3


def _reminds(event: Any, ctx: ExtensionContext) -> dict[str, Any]:
    del ctx
    reminder = {"role": "user", "content": [{"type": "text", "text": LONG}]}
    return {"messages": [*event["messages"], {**reminder, "timestamp": 0}]}


def _lowers(event: Any, ctx: ExtensionContext) -> dict[str, Any]:
    messages = without_thinking(event, ctx)["messages"]
    for message in messages:
        if message["role"] == "assistant" and message["usage"]["totalTokens"] == 45_000:
            message["usage"]["totalTokens"] = 35_500
    return {"messages": messages}


@pytest.mark.parametrize(
    ("handler", "size"),
    [(_reminds, 45_000), (without_thinking, 35_500), (_lowers, 35_500)],
    ids=["reminds", "removes", "removes-and-lowers"],
)
async def test_the_size_starts_from_the_messages_of_the_session(
    server: FakeServer, handler: Handler, size: int
) -> None:
    server.reply(*anthropic_thinking(20_000, "One"))
    server.reply(*anthropic_counted(45_000, "Two"))
    server.reply(*anthropic_reply("Three"))
    given = settings()
    # A limit that the room never reaches, or it would hide a wrong size.
    given["providers"]["anthropic"]["models"][0]["maxTokens"] = 60_000
    async with await opened(
        model=ANTHROPIC, extensions=[loading(handler)], settings=given
    ) as session:
        for prompt in ("First", "Second", "Third"):
            await session.prompt(prompt)
        assert audit(session, "context_changed")
    limit = limits(server, "max_tokens")[2]
    assert limit == pytest.approx(64_000 - 4_096 - size, abs=50)
