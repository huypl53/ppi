"""What a compaction keeps is measured as if `context` handlers took nothing out (#95).

A `context` handler that takes old reasoning out of every request keeps the provider's
count low, so the rate of #94 saw a context that grew more slowly than the session does,
and a compaction kept more than `keepRecentTokens`. What the handlers took out of the
request of an answer comes off the estimate between the answers now. Text and images are
apart, as everywhere in the rate. All numbers are for a window of 64,000 tokens, two
characters per token, and `keepRecentTokens` 20,000.
"""

import base64
from pathlib import Path
from typing import Any, cast

import pytest
from fake_server import FakeServer, Reply, openai_chunk, openai_reply
from test_compaction import opened
from test_context_size import Handler, loading
from test_count_rate import SYSTEM, VIETNAMESE, settings_for

from ppi import (
    ExtensionAPI,
    ExtensionContext,
    SessionBeforeCompactEvent,
    import_session,
)
from ppi._compaction import count_rate
from ppi._context import projected
from ppi._session_file import Entry
from ppi._types import (
    AgentMessage,
    Content,
    ImageContent,
    TextContent,
    ThinkingContent,
)

type Removed = tuple[int, int]
"""What `context` handlers took out of a request: the text and the images, by the
estimate, as `count_rate` gets it."""

THINKING = "z" * 4_000
"""Reasoning of 1,000 estimated tokens: 2,000 for the provider at two per token."""
PNG = base64.b64encode(
    b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + (2_000).to_bytes(4, "big") * 2
).decode()
"""An image of 1,200 tokens to ppi and to the provider."""


# The rate itself: the example of the issue.


def example(
    handler: bool, images: bool = False
) -> tuple[list[tuple[Entry, list[AgentMessage]]], dict[str, Removed | None] | None]:
    """Ten answers, each with 4,000 characters of thinking and an image in each turn
    if `images`. The provider counts two characters per token and each image at 1,200.
    With `handler`, a `context` handler takes the reasoning and the images of every
    answer but the last out of each request, so the usage of each answer is what the
    provider counted for what it really got. Returned apart from the entries, as
    `prepare` gets it from the session: what was taken out of the request of each
    answer, by the estimate of its text and of its images."""
    words = "x" * 4_000
    found: list[tuple[Entry, list[AgentMessage]]] = []
    taken: dict[str, Removed | None] = {}
    sent: list[str] = []
    seen_images: list[int] = []
    for n in range(10):
        blocks: list[Content] = [{"type": "text", "text": words}]
        if images:
            blocks.append({"type": "image", "data": PNG, "mimeType": "image/png"})
        found.append(
            (
                {"id": f"u{n}", "type": "message"},
                [
                    cast(
                        AgentMessage,
                        {"role": "user", "content": blocks, "timestamp": n},
                    )
                ],
            )
        )
        sent.append(words)
        seen_images.append(1_200 if images else 0)
        # What the handlers send of the answers so far: no reasoning and no image
        # from the answers before the last one.
        visible = list(sent)
        if handler:
            for old in range(n - 1):
                visible[2 * old + 1] = ""
        prompt = sum(map(len, visible)) // 2 + sum(seen_images[-1:])
        content: list[TextContent | ThinkingContent] = [
            {"type": "thinking", "thinking": words},
            {"type": "text", "text": "ok"},
        ]
        found.append(
            (
                {"id": f"a{n}", "type": "message"},
                [
                    cast(
                        AgentMessage,
                        {
                            "role": "assistant",
                            "content": content,
                            "usage": {"totalTokens": prompt + 2001, "output": 2001},
                            "provider": "p",
                            "model": "m",
                            "timestamp": n,
                        },
                    )
                ],
            )
        )
        # The reasoning of the n - 1 answers before the last, and the images of the
        # n turns before this one, are what the handlers took out.
        taken[f"a{n}"] = (
            (1_000 * max(n - 1, 0), 1_200 * n if images else 0) if handler else (0, 0)
        )
        sent.append(words)
    return found, taken


def test_the_example_of_the_issue() -> None:
    found, taken = example(handler=True)
    # Without what was removed, the rate is as wrong as the issue says.
    assert round(count_rate(found), 2) == 1.11
    # With it, 2.0, as without a handler.
    assert round(count_rate(found, taken), 2) == 2.0
    found, taken = example(handler=False)
    assert round(count_rate(found), 2) == 2.0
    assert round(count_rate(found, taken), 2) == 2.0


def test_the_same_amount_out_of_every_request_changes_nothing() -> None:
    found, _ = example(handler=False)
    same = {str(entry["id"]): (3_000, 600) for entry, _ in found}
    assert round(count_rate(found, same), 2) == 2.0


def test_what_the_handlers_added_comes_off_too() -> None:
    # A negative removal is something added, which the provider counted in every
    # request but the first: 500 more estimated tokens with each answer.
    found, _ = example(handler=False)
    added: dict[str, Removed | None] = {f"a{n}": (-500 * n, 0) for n in range(10)}
    assert round(count_rate(found, added), 2) == 1.6


def test_more_taken_out_than_lies_between_the_answers_leaves_the_rate_at_one() -> None:
    # What is taken out grows faster than the conversation, so less than 1,000 estimated
    # tokens remain between the two answers.
    found, _ = example(handler=False)
    growing: dict[str, Removed | None] = {f"a{n}": (10_000 * n, 0) for n in range(10)}
    assert count_rate(found, growing) == 1.0


def test_images_taken_out_are_not_subtracted_from_the_growth() -> None:
    # The handler takes the images of the old turns out too. The provider never counted
    # them in the growth, so they are not subtracted from it: the rate is that of the
    # text. Counted as text, the images would come off the estimate but not the growth,
    # and the rate would be above 2.
    found, maybe = example(handler=True, images=True)
    assert maybe is not None
    taken: dict[str, Removed] = {key: gone for key, gone in maybe.items() if gone}
    assert round(count_rate(found, taken), 2) == 2.0
    as_text = {key: (gone[0] + gone[1], 0) for key, gone in taken.items()}
    assert round(count_rate(found, as_text), 2) != 2.0
    # Without the correction, the images that are gone make the rate lower still.
    assert round(count_rate(found), 2) < 1.11


def test_an_answer_whose_removed_is_not_known_ends_the_row() -> None:
    found, taken = example(handler=True)
    assert taken is not None
    # Of the first answer it is not known, so the row is as short as if that answer
    # were not there: the same rate, from the second answer on.
    taken["a0"] = None
    assert round(count_rate(found, taken), 2) == 2.0
    # Only one answer whose removed is known: not two, so all count as if nothing
    # was taken out, as today.
    for n in range(9):
        taken[f"a{n}"] = None
    assert round(count_rate(found, taken), 2) == 1.11


def test_a_continued_session_without_a_handler_keeps_its_rate() -> None:
    # Nothing was taken out, and it is not known: taken as 0, as today.
    found, _ = example(handler=False)
    unknown = {str(entry["id"]): None for entry, _ in found}
    assert round(count_rate(found, unknown), 2) == 2.0


# Through the SDK, with a server whose usage follows everything that it got.


def strips(event: Any, ctx: ExtensionContext) -> dict[str, Any]:
    """Old reasoning is not sent again. The last answer keeps its own, as pi does."""
    del ctx
    for message in event["messages"][:-2]:
        if message["role"] == "assistant":
            message["content"] = [
                b for b in message["content"] if b["type"] != "thinking"
            ]
    return {"messages": event["messages"]}


def reminds(event: Any, ctx: ExtensionContext) -> dict[str, Any]:
    """A reminder is added to every request."""
    del ctx
    reminder = {
        "role": "user",
        "content": [{"type": "text", "text": "Remember the plan."}],
        "timestamp": 0,
    }
    return {"messages": [*event["messages"], reminder]}


def drops_images(event: Any, ctx: ExtensionContext) -> dict[str, Any]:
    """The images of the old turns are not sent again."""
    del ctx
    for message in event["messages"][:-2]:
        if message["role"] == "user":
            message["content"] = [b for b in message["content"] if b["type"] != "image"]
    return {"messages": event["messages"]}


def thinking_reply(text: str) -> list[Any]:
    """An answer that reasons first, in the field of OpenRouter."""
    start, *_, stop, usage, done = openai_reply("")
    return [
        start,
        openai_chunk({"reasoning_content": THINKING}),
        openai_chunk({"content": text}),
        stop,
        usage,
        done,
    ]


def follows_all(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> None:
    """The usage of the server follows everything that it got: the text at two
    characters per token, the reasoning as it is sent back, each image at 1,200."""
    original = server._next_reply

    def next_reply(body: dict[str, Any]) -> Reply:
        reply = original(body)
        total = 0
        for message in body["messages"]:
            if message["role"] == "system" or message["content"] is None:
                continue
            content = message["content"]
            if isinstance(content, str):
                total += len(content)
            else:
                for block in content:
                    if block.get("type") == "image_url":
                        total += 2 * 1_200
                    else:
                        total += len(block.get("text", ""))
            total += len(message.get("reasoning_content") or "")
        prompt = int(total / 2) + SYSTEM
        return Reply(
            tuple(
                part.replace(
                    '"prompt_tokens": 1000', f'"prompt_tokens": {prompt}'
                ).replace('"total_tokens": 1200', f'"total_tokens": {prompt + 200}')
                if isinstance(part, str)
                else part
                for part in reply.parts
            ),
            reply.status,
            reply.content_type,
            reply.to,
        )

    monkeypatch.setattr(server, "_next_reply", next_reply)


BEFORE: list[SessionBeforeCompactEvent] = []


def sees(pi: ExtensionAPI) -> None:
    """An extension that is told what a compaction is about to summarize."""
    pi.on("session_before_compact")(lambda event, ctx: BEFORE.append(event))


async def run(
    server: FakeServer,
    handler: Handler | None,
    *,
    turns: int,
    images: bool = False,
    again: Path | None = None,
) -> SessionBeforeCompactEvent:
    """Prompts of VIETNAMESE until the session compacts once. Every answer reasons."""
    BEFORE.clear()
    for _ in range(turns):
        server.reply(*thinking_reply("ok"))
    server.reply(*openai_reply("Summary"))
    extensions = [sees, *([loading(handler)] if handler else [])]
    settings = settings_for(server)
    pictures: list[ImageContent] = (
        [{"type": "image", "data": PNG, "mimeType": "image/png"}] if images else []
    )
    async with await opened(
        again, model="proxy/small", settings=settings, extensions=extensions
    ) as session:
        for _ in range(turns):
            await session.prompt(VIETNAMESE, images=pictures)
            if BEFORE:
                break
    assert len(BEFORE) == 1, len(BEFORE)
    return BEFORE[0]


def as_counted(event: SessionBeforeCompactEvent) -> tuple[int, int]:
    """What the provider counts in the part from the first kept entry on, as the session
    has it: the text and reasoning at two characters per token, and the images apart at
    1,200 each."""
    entries = projected(event["branchEntries"])
    first = event["preparation"]["firstKeptEntryId"]
    start = next(i for i, (entry, _) in enumerate(entries) if entry["id"] == first)
    text = images = 0
    for _, found in entries[start:]:
        for message in found:
            if message["role"] not in ("user", "assistant"):
                continue
            content = cast(list[Content], message["content"])
            for block in content:
                if block["type"] == "image":
                    images += 1_200
                elif block["type"] == "thinking":
                    text += len(block["thinking"]) // 2
                elif block["type"] == "text":
                    text += len(block["text"]) // 2
    return text, images


def kept_text(event: SessionBeforeCompactEvent) -> int:
    return as_counted(event)[0]


@pytest.fixture(autouse=True)
def key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROXY_KEY", "fake")


async def test_old_reasoning_taken_out_keeps_20000_as_the_session_has_it(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The handler keeps the provider's count low, so the session is compacted later.
    Then the kept part is about 20,000 as the session has it, with what the handler
    will take out of it later, and not the 58,000 of the unchanged code."""
    follows_all(server, monkeypatch)
    event = await run(server, strips, turns=60)
    kept_ = kept_text(event)
    assert 19_000 <= kept_ <= 26_000, kept_


async def test_without_a_handler_the_same_session_keeps_20000(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    follows_all(server, monkeypatch)
    event = await run(server, None, turns=20)
    assert 19_000 <= kept_text(event) <= 21_000


async def test_a_reminder_added_to_every_request_changes_nothing(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    follows_all(server, monkeypatch)
    event = await run(server, reminds, turns=20)
    assert 19_000 <= kept_text(event) <= 21_000


async def test_old_images_taken_out_keep_the_rate_of_the_text(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every prompt has an image of 1,200 tokens, and the handler takes the old ones
    out. The provider's count grows less than the session by the images only, and
    those the rate does not scale: so it stays that of the text, and the kept part is
    about 20,000 as the session has it, images included. Without the correction
    37,000 are kept."""
    follows_all(server, monkeypatch)
    event = await run(server, drops_images, turns=20, images=True)
    text, images = as_counted(event)
    assert 19_000 <= text + images <= 21_000, (text, images)


async def test_a_continued_session_with_and_without_a_handler(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A handler that begins in the middle of a session: what it took out of the answers
    before is not known. Continued without a handler, the rate is as today, from all the
    answers. Continued with one, only the answers of this process count, as long as there
    are two; with one, all count as if nothing was taken out."""
    follows_all(server, monkeypatch)
    # Ten turns with the reasoning sent back, counted by the provider as it got them.
    for _ in range(10):
        server.reply(*thinking_reply("ok"))
    async with await opened(
        model="proxy/small", settings=settings_for(server)
    ) as session:
        for _ in range(10):
            await session.prompt(VIETNAMESE)
    assert session.session_file
    # Continued without a handler: the rate is as today, from all the answers.
    event = await run(server, None, turns=20, again=session.session_file)
    assert 19_000 <= kept_text(event) <= 21_000
    # Continued with the handler: the old answers are not trusted, and those of this
    # process give the rate.
    copied = import_session(session.session_file)
    event = await run(server, strips, turns=60, again=copied)
    assert 19_000 <= kept_text(event) <= 21_000, kept_text(event)
