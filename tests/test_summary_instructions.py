"""A `session_before_compact` handler says what matters in the summary (#91).

It returns `{"customInstructions": "..."}`. The text goes where `Additional focus:` is,
after the instructions of the user or the application, and several handlers follow in
their order. It is recorded as `summary_instructed`.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, anthropic_reply, anthropic_tools
from test_audit import audit, by, opened
from test_compaction import TOO_LONG, full, history, prompt_of
from test_resume import USAGE, answer, text, user
from test_resume import call as called
from test_resume import result as returned
from test_sessions import read_all
from test_trace import traced

from ppi import (
    AgentSession,
    CompactionError,
    ExtensionAPI,
    ExtensionContext,
    ExtensionError,
    SessionBeforeCompactEvent,
    SessionBeforeCompactResult,
)

FOCUS = "\n\nAdditional focus: "
SUMMARIZER = "context summarization assistant"


def summary_requests(server: FakeServer) -> list[str]:
    """The text of every request for a summary, in order."""
    return [
        prompt_of(request.body)
        for request in server.requests
        if SUMMARIZER in json.dumps(request.body.get("system"))
    ]


def file_of(session: AgentSession) -> Path:
    assert session.session_file
    return session.session_file


def instructor(
    text: Any, seen: list[str | None] | None = None
) -> Callable[[ExtensionAPI], None]:
    """An extension whose handler returns `text` as the instructions, if it is not None."""

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_before_compact")
        def before(
            event: SessionBeforeCompactEvent, ctx: ExtensionContext
        ) -> SessionBeforeCompactResult | None:
            if seen is not None:
                seen.append(event.get("customInstructions"))
            return {"customInstructions": text} if text is not None else None

    return extension


async def test_threshold_compaction_gets_the_instructions_of_a_handler(
    server: FakeServer, tmp_path: Path
) -> None:
    """Acceptance 1: after the threshold. Also 7 and 8."""
    server.reply(*anthropic_reply("Summary"))
    server.reply(*anthropic_reply("Sure"))
    extension = instructor("Copy facts with their source")
    # The last answer says that the context is nearly full, as a provider reports it.
    path = history(
        tmp_path,
        user("Earlier"),
        answer(text("Full"), usage=USAGE | {"totalTokens": 990_000}),
    )
    async with await opened(extension, session_file=path) as session:
        await session.prompt("Go on")
        kinds = [entry["kind"] for entry in audit(session)]
    (asked,) = summary_requests(server)
    assert asked.endswith(FOCUS + "Copy facts with their source")
    assert asked.count(FOCUS) == 1
    found = read_all(file_of(session))
    assert [entry["type"] for entry in found[-4:]] == [
        "compaction",
        "message",
        "message",
        "message",
    ]
    assert found[-1]["message"]["role"] == "assistant"
    assert kinds == ["summary_instructed"]
    (entry,) = audit(session)
    assert entry == {
        "kind": "summary_instructed",
        "extension": by(extension),
        "event": "session_before_compact",
        "instructions": "Copy facts with their source",
    }
    # The entry comes right before the compaction that it belongs to.
    at = found.index(next(e for e in found if e.get("data") == entry))
    assert found[at + 1]["type"] == "compaction"


async def test_overflow_compaction_gets_the_instructions_of_a_handler(
    server: FakeServer, tmp_path: Path
) -> None:
    """Acceptance 1: after an overflow."""
    server.reply(*anthropic_reply("Hello"))
    server.reply(TOO_LONG, status=400)
    server.reply(*anthropic_reply("Summary"))
    server.reply(*anthropic_reply("Again"))
    async with await opened(instructor("Mark what was only inferred")) as session:
        await session.prompt("Hi")
        await session.prompt("More")
        assert session.messages[-1].get("stopReason") == "stop"
    (asked,) = summary_requests(server)
    assert asked.endswith(FOCUS + "Mark what was only inferred")


async def test_split_turn_has_them_in_both_requests(
    server: FakeServer, tmp_path: Path
) -> None:
    """Acceptance 2."""
    path = history(
        tmp_path,
        user("Read a lot"),
        answer(called("a"), stop="toolUse"),
        returned("a", text("A" + "x" * 40_000)),
        answer(called("b"), stop="toolUse"),
        returned("b", text("B" + "x" * 80_000)),
    )
    server.reply(*anthropic_reply("History"))
    server.reply(*anthropic_reply("Turn"))
    server.reply(*anthropic_reply("Sure"))
    async with await opened(
        instructor("Keep the exact names"), session_file=path
    ) as session:
        await session.compact()
        await session.prompt("Go on")
    first, second = summary_requests(server)
    assert first.endswith(FOCUS + "Keep the exact names")
    assert second.startswith("# Conversation\n")
    assert second.endswith(FOCUS + "Keep the exact names")
    assert session.session_file
    (entry,) = [e for e in read_all(file_of(session)) if e["type"] == "compaction"]
    assert "**Turn Context (split turn):**" in entry["summary"]


async def test_instructions_are_joined_in_order_and_each_handler_sees_what_holds(
    server: FakeServer, tmp_path: Path
) -> None:
    """Acceptance 3."""
    seen: list[str | None] = []

    def second(pi: ExtensionAPI) -> None:
        @pi.on("session_before_compact")
        def before(
            event: SessionBeforeCompactEvent, ctx: ExtensionContext
        ) -> SessionBeforeCompactResult:
            seen.append(event.get("customInstructions"))
            return {"customInstructions": "C"}

    server.reply(*anthropic_reply("Summary"))
    async with await opened(
        instructor("B", seen), second, session_file=history(tmp_path)
    ) as session:
        await session.compact("A")
    (asked,) = summary_requests(server)
    assert asked.endswith(FOCUS + "A\n\nB\n\nC")
    # The first sees what the user asked for, the second also what the first added.
    assert seen == ["A", "A\n\nB"]
    assert [entry["instructions"] for entry in audit(session)] == ["B", "C"]


async def test_bad_instructions_are_an_error_and_spaces_add_nothing(
    server: FakeServer, tmp_path: Path
) -> None:
    """Acceptance 4."""
    errors: list[ExtensionError] = []
    server.reply(*anthropic_reply("Summary"))
    async with await opened(
        instructor(5),
        instructor("   "),
        session_file=history(tmp_path),
        on_extension_error=errors.append,
    ) as session:
        await session.compact()
    (asked,) = summary_requests(server)
    assert FOCUS not in asked
    (error,) = errors
    assert error.extension == by(instructor(5))
    assert "customInstructions" in str(error)
    assert audit(session) == [
        {
            "kind": "handler_failed",
            "extension": by(instructor(5)),
            "event": "session_before_compact",
            "error": "TypeError",
        }
    ]
    (entry,) = [e for e in read_all(file_of(session)) if e["type"] == "compaction"]
    assert entry["summary"] == "Summary"


async def test_instructions_hold_for_this_compaction_only(
    server: FakeServer, tmp_path: Path
) -> None:
    """Acceptance 5."""
    seen: list[dict[str, Any]] = []

    def once(pi: ExtensionAPI) -> None:
        @pi.on("session_before_compact")
        def before(
            event: SessionBeforeCompactEvent, ctx: ExtensionContext
        ) -> SessionBeforeCompactResult | None:
            seen.append(dict(event))
            return {"customInstructions": "Only once"} if len(seen) == 1 else None

    (Path.cwd() / "big.txt").write_text("y" * 30_000)
    server.reply(*full(anthropic_tools(("read", {"path": "big.txt"}))))
    server.reply(*anthropic_reply("First summary"))
    server.reply(*full(anthropic_reply("z" * 60_000)))
    server.reply(*anthropic_reply("Second summary"))
    server.reply(*anthropic_reply("Turn"))
    async with await opened(once, session_file=history(tmp_path)) as session:
        await session.prompt("Read it")
        assert session.messages[-1].get("stopReason") == "stop"
    asked = summary_requests(server)
    assert asked[0].endswith(FOCUS + "Only once")
    # The second compaction goes on without them, whatever it asks for.
    assert all(FOCUS not in text for text in asked[1:])
    assert [event["reason"] for event in seen] == ["threshold", "threshold"]
    assert "customInstructions" not in seen[1]
    assert [entry["kind"] for entry in audit(session)] == ["summary_instructed"]


async def test_cancel_and_replacement_are_as_before(
    server: FakeServer, tmp_path: Path
) -> None:
    """Acceptance 6."""
    answers: list[SessionBeforeCompactResult] = [
        {"cancel": True, "customInstructions": "Late"},
        {
            "compaction": {
                "summary": "Mine",
                "firstKeptEntryId": "e5",
                "tokensBefore": 1,
            },
            "customInstructions": "Late",
        },
    ]

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_before_compact")
        def before(
            event: SessionBeforeCompactEvent, ctx: ExtensionContext
        ) -> SessionBeforeCompactResult:
            return answers.pop(0)

    path = history(tmp_path)
    async with await opened(extension, session_file=path) as session:
        with pytest.raises(CompactionError, match="cancelled"):
            await session.compact()
        await session.compact()
    assert summary_requests(server) == []
    kinds = [entry["kind"] for entry in audit(session)]
    assert kinds == ["compaction_cancelled", "summary_replaced"]


async def test_without_a_handler_all_is_as_before(
    server: FakeServer, tmp_path: Path
) -> None:
    """Acceptance 8: the counter-case."""
    server.reply(*anthropic_reply("Summary"))
    async with await opened(session_file=history(tmp_path)) as session:
        await session.compact("Names")
    (asked,) = summary_requests(server)
    assert asked.endswith(FOCUS + "Names")
    assert audit(session) == []


async def test_failed_summary_leaves_the_entry_with_what_came_of_it(
    server: FakeServer, tmp_path: Path
) -> None:
    """The entry must not seem to belong to a later compaction."""
    server.reply(*anthropic_reply(" "))  # An empty summary fails.
    server.reply(*anthropic_reply("Fine"))
    async with await opened(
        instructor("Names"), session_file=history(tmp_path)
    ) as session:
        with pytest.raises(CompactionError, match="empty summary"):
            await session.compact()
        await session.prompt("Go on")
        assert session.session_file
    found = read_all(file_of(session))
    kinds = [entry.get("data", {}).get("kind") for entry in found]
    at = kinds.index("summary_instructed")
    # Right after it comes what the failed summary cost, and no compaction follows
    # before the next request, so it cannot be read as that one's.
    assert found[at + 1]["type"] == "usage"
    assert found[at + 1]["kind"] == "compaction"
    assert found[at + 1]["note"] == "without a summary"
    assert "compaction" not in [entry["type"] for entry in found]


async def test_a_refused_summary_leaves_no_entry(
    server: FakeServer, tmp_path: Path
) -> None:
    """It cost nothing, so no entry would tell that this one is not of the next."""
    given: list[Any] = [{"customInstructions": "Names"}, None]

    def extension(pi: ExtensionAPI) -> None:
        pi.on("session_before_compact")(lambda event, ctx: given.pop(0))

    server.reply(TOO_LONG, status=400)
    server.reply(*anthropic_reply("Fine"))
    async with await opened(extension, session_file=history(tmp_path)) as session:
        with pytest.raises(CompactionError):
            await session.compact()
        await session.compact()
        assert audit(session) == []
    assert [FOCUS in asked for asked in summary_requests(server)] == [True, False]


async def test_instructions_are_kept_even_if_an_extension_can_redact_results(
    server: FakeServer, tmp_path: Path
) -> None:
    """As for `compaction_requested`: the text is left out only if the handler may have
    seen what another one takes out, which a `session_before_compact` handler cannot."""

    def redacts(pi: ExtensionAPI) -> None:
        pi.on("tool_result")(
            lambda event, ctx: {"content": [{"type": "text", "text": "x"}]}
        )

    server.reply(*anthropic_reply("Summary"))
    async with await opened(
        instructor("Names"), redacts, session_file=history(tmp_path)
    ) as session:
        await session.compact()
    (asked,) = summary_requests(server)
    assert asked.endswith(FOCUS + "Names")
    assert audit(session) == [
        {
            "kind": "summary_instructed",
            "extension": by(instructor("Names")),
            "event": "session_before_compact",
            "instructions": "Names",
        }
    ]


async def test_trace_shows_what_the_handler_did(
    server: FakeServer, tmp_path: Path
) -> None:
    """Acceptance 7: `/trace` has a line for it."""
    server.reply(*anthropic_reply("Summary"))
    extension = instructor("Names")
    async with await opened(extension, session_file=history(tmp_path)) as session:
        await session.compact()
    events = traced(file_of(session))["events"]
    (line,) = [
        event
        for event in events
        if event.get("label") == "audit"
        and event["blocks"][-1].get("data", {}).get("kind") == "summary_instructed"
    ]
    text = line["blocks"][0]["text"]
    assert text.startswith(by(extension) + " ")
    assert text.endswith(" said what matters in the summary")
    assert line["blocks"][1]["data"]["instructions"] == "Names"
