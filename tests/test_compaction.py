"""Compaction: the older part of a long conversation is replaced with a summary."""

import asyncio
import json
import os
import re
import shutil
import threading
from collections.abc import AsyncGenerator, Callable
from pathlib import Path
from typing import Any, cast

import pytest
from fake_server import (
    Barrier,
    FakeServer,
    anthropic_block,
    anthropic_reply,
    anthropic_stop,
    anthropic_tools,
    responses_message,
    responses_reasoning,
    responses_reply,
)
from real_pi import run_pi
from test_abort import HOW
from test_cli import run
from test_extension_events import until
from test_extensions import write as save
from test_providers import acme
from test_resume import USAGE, answer, conversation, text, user, write
from test_resume import call as called
from test_resume import result as returned
from test_retry import EVERY_API, Api, outline, refusal, settings
from test_sessions import Entry, read

from ppi import (
    AgentEvent,
    AgentSession,
    CompactionError,
    ExtensionAPI,
    ExtensionContext,
    ExtensionError,
    PpiError,
    SessionBeforeCompactEvent,
    SessionBeforeCompactResult,
    SessionClosedError,
    SessionCompactEvent,
    SessionFileError,
    StreamEvent,
    StreamRequest,
    create_agent_session,
    import_session,
)

__all__ = ["settings"]

LONG = "x" * 40_000
"""About 10,000 tokens. The last 20,000 are kept."""
TOO_LONG = refusal("prompt is too long: 9 tokens > 8 maximum")


def full(parts: list[Any]) -> list[Any]:
    """An answer after which the context of a million tokens is almost full."""
    count = '"input_tokens": 25'
    assert count in parts[0]
    return [parts[0].replace(count, '"input_tokens": 990000'), *parts[1:]]


def history(tmp_path: Path, *more: Entry) -> Path:
    """A session that is long enough to be compacted. The entry e3 is the first kept."""
    return import_session(
        write(
            tmp_path / "long.jsonl",
            user([text(f"First {LONG}")]),
            answer(text("One")),
            user([text(f"Second {LONG}")]),
            answer(text("Two")),
            user([text(f"Third {LONG}")]),
            answer(text("Three")),
            *more,
        )
    )


async def opened(path: Path | None = None, **options: Any) -> AgentSession:
    return await create_agent_session(session_file=path, **options)


def stored(session: AgentSession, start: int = 0) -> list[Entry]:
    assert session.session_file
    found = read(session.session_file)[start:]
    # An imported session gets one, and where depends on what else is saved.
    return [entry for entry in found if entry["type"] != "thinking_level_change"]


def compactions(session: AgentSession) -> list[Entry]:
    return [entry for entry in stored(session) if entry["type"] == "compaction"]


def check_unchanged(path: Path, original: bytes) -> None:
    """Only the cost of a summary that came to nothing may have been added."""
    now = path.read_bytes()
    assert now.startswith(original)
    for line in now[len(original) :].splitlines():
        entry = json.loads(line)
        # That of opening the session waits for the next entry.
        if (
            entry["type"] != "thinking_level_change"
            and entry.get("customType") != "ppi.audit"
        ):
            assert (entry["type"], entry["kind"]) == ("usage", "compaction")
            assert entry["usage"]["totalTokens"]


def prompt_of(body: dict[str, Any]) -> str:
    """The text of a request for a summary, for any of the APIs."""
    message = (body.get("messages") or body["input"])[-1]
    content = message["content"]
    return content if isinstance(content, str) else content[0]["text"]


def begins(server: FakeServer) -> list[tuple[str, str]]:
    """How each message of the last request begins."""
    return [
        (role, (content if isinstance(content, str) else json.dumps(content))[:20])
        for role, content in (turn[:2] for turn in conversation(server) if turn[1:])
    ]


def summary(value: str) -> str:
    return (
        "The conversation history before this point was compacted into the following "
        f"summary:\n\n<summary>\n{value}\n</summary>"
    )


async def test_long_conversation_is_summarized_and_goes_on(
    server: FakeServer, tmp_path: Path
) -> None:
    path = history(tmp_path)
    original = path.read_bytes()
    server.reply(*anthropic_reply("They said hello"))
    server.reply(*anthropic_reply("Four"))
    events: list[AgentEvent] = []
    async with await opened(path) as session:
        before = session.usage["totalTokens"]
        session.subscribe(events.append)
        result = await session.compact("Mind the names")
        spent = session.usage["totalTokens"] - before
        await session.prompt("Fourth")
        total = session.usage
        live = server.requests[-1].body["messages"]

    asked = server.requests[0].body
    assert "tools" not in asked
    assert "context summarization assistant" in json.dumps(asked["system"])
    assert prompt_of(asked).startswith("<conversation>\n[User]: First xxx")
    assert "x\n\n[Assistant]: One\n</conversation>\n\nThe messages" in prompt_of(asked)
    assert prompt_of(asked).endswith("\n\nAdditional focus: Mind the names")
    assert "Second" not in prompt_of(asked)

    # Everything stays in the file, and the entry has the fields of pi.
    assert path.read_bytes().startswith(original)
    (entry,) = compactions(session)
    assert list(entry) == [
        *("type", "id", "parentId", "timestamp", "summary", "firstKeptEntryId"),
        *("tokensBefore", "usage", "details", "fromHook"),
    ]
    assert entry["summary"] == "They said hello"
    assert entry["firstKeptEntryId"] == "e3"
    assert entry["fromHook"] is False
    assert entry["details"] == {"readFiles": [], "modifiedFiles": []}
    assert entry["usage"]["totalTokens"] == spent == 45

    shown = [{**event} for event in events if "compaction" in event["type"]]
    assert shown == [
        {"type": "compaction_start", "reason": "manual"},
        {
            "type": "compaction_end",
            "reason": "manual",
            "result": result,
            "aborted": False,
            "willRetry": False,
        },
    ]
    assert result["summary"] == "They said hello"
    assert 20_000 < result.get("estimatedTokensAfter", 0) < 21_000

    assert conversation(server)[0] == ("user", summary("They said hello"))
    assert [said for _, said in begins(server)][1:] == [
        *("Second xxxxxxxxxxxxx", "Two", "Third xxxxxxxxxxxxxx", "Three", "Fourth")
    ]

    # Opened again, it goes on with the same conversation and the same usage.
    server.reply(*anthropic_reply("Five"))
    async with await opened(path) as session:
        assert session.usage == total
        await session.prompt("Fifth")
    assert server.requests[-1].body["messages"][: len(live) - 1] == live[:-1]


async def test_full_context_is_compacted_before_the_next_prompt(
    server: FakeServer, tmp_path: Path
) -> None:
    usage = USAGE | {"totalTokens": 990_000}
    path = history(tmp_path, user("More"), answer(text("Full"), usage=usage))
    server.reply(*anthropic_reply("Summary"))
    server.reply(*anthropic_reply("Sure"))
    async with await opened(path) as session:
        await session.prompt("Go on")
    assert outline(stored(session, 9)) == ["compaction", "system", "user", "stop"]
    assert compactions(session)[0]["tokensBefore"] == 990_000
    assert len(server.requests) == 2


async def test_full_context_is_compacted_between_turns_and_after_the_answer(
    server: FakeServer, tmp_path: Path
) -> None:
    (Path.cwd() / "big.txt").write_text("y" * 30_000)
    server.reply(*full(anthropic_tools(("read", {"path": "big.txt"}))))
    server.reply(*anthropic_reply("First summary"))
    server.reply(*full(anthropic_reply("z" * 60_000)))
    server.reply(*anthropic_reply("Second summary"))
    server.reply(*anthropic_reply("Turn"))
    reasons = []
    async with await opened(history(tmp_path)) as session:
        session.subscribe(
            lambda event: (
                reasons.append(event["reason"])
                if event["type"] == "compaction_start"
                else None
            )
        )
        await session.prompt("Read it")
        # What was compacted meanwhile is still part of the run.
        assert [m["role"] for m in session.messages][-1] == "assistant"
    assert outline(stored(session, 7)) == [
        *("system", "user", "toolUse", "toolResult", "compaction", "stop"),
        "compaction",
    ]
    assert reasons == ["threshold", "threshold"]
    first, second = compactions(session)
    # The second one goes on from the first, and stores the prompt and tools too.
    assert "<previous-summary>\nFirst summary\n" in prompt_of(server.requests[3].body)
    assert second["summary"].startswith("Second summary")
    for entry in (first, second):
        assert [tool["name"] for tool in entry["systemMessage"]["toolsAdded"]] == [
            *("read", "bash", "edit", "write")
        ]
        assert entry["systemMessage"]["sections"]
    call, result = server.requests[2].body["messages"][-2:]
    assert call["content"][0]["type"] == "tool_use"
    assert result["content"][0]["type"] == "tool_result"


@EVERY_API
async def test_overflow_is_compacted_once_and_sent_again(
    server: FakeServer, settings: dict[str, Any], api: Api
) -> None:
    server.reply(*api.answer(f"Hello {'z' * 400}"))
    server.reply(TOO_LONG, status=400)
    server.reply(*api.answer("Summary"))
    server.reply(*api.answer("Again"))
    events: list[AgentEvent] = []
    async with await opened(model=api.model, settings=settings) as session:
        await session.prompt("Hi")
        session.subscribe(events.append)
        await session.prompt("More")
        assert session.messages[-1].get("stopReason") == "stop"
        roles = [message["role"] for message in session.messages]
    assert roles == ["system", "custom", "user", "assistant"]
    found = stored(session, 5)
    assert outline(found) == [
        *("stop", "user", "error", "context_edit", "compaction", "stop")
    ]
    assert found[3]["targetId"] == found[2]["id"]
    assert found[4]["firstKeptEntryId"] == found[1]["id"]
    names = [
        (event["type"], event.get("willRetry"))
        for event in events
        if event["type"] in ("agent_end", "compaction_end", "agent_settled")
    ]
    assert names == [
        *(("agent_end", False), ("compaction_end", True), ("agent_end", False)),
        ("agent_settled", None),
    ]
    assert "Hello" in prompt_of(server.requests[2].body)
    last = json.dumps(server.requests[3].body)
    assert "Summary" in last
    assert "More" in last
    assert "zzz" not in last


@EVERY_API
async def test_second_overflow_ends_the_prompt(
    server: FakeServer, settings: dict[str, Any], api: Api
) -> None:
    server.reply(*api.answer("Hello"))
    server.reply(TOO_LONG, status=400)
    server.reply(*api.answer("Summary"))
    server.reply(TOO_LONG, status=400)
    async with await opened(model=api.model, settings=settings) as session:
        await session.prompt("Hi")
        await session.prompt("More")
        assert "too long" in session.messages[-1].get("errorMessage", "")
        assert len(server.requests) == 4
        # The next prompt gets its own chance.
        server.reply(TOO_LONG, status=400)
        server.reply(*api.answer("Shorter"))
        server.reply(*api.answer("Again"))
        await session.prompt("Now")
        assert session.messages[-1].get("stopReason") == "stop"
    assert outline(stored(session, 5)) == [
        *("stop", "user", "error", "context_edit", "compaction", "error"),
        *("user", "error", "context_edit", "compaction", "stop"),
    ]


async def test_cut_never_separates_a_call_from_its_result(
    server: FakeServer, tmp_path: Path
) -> None:
    """And the beginning of a long turn gets a summary of its own."""
    path = history(
        tmp_path,
        user("Read a lot"),
        answer(called("a"), stop="toolUse"),
        returned("a", text(f"A{LONG}")),
        answer(called("b"), stop="toolUse"),
        returned("b", text(f"B{LONG}{LONG}")),
    )
    server.reply(*anthropic_reply("History"))
    server.reply(*anthropic_reply("Turn"))
    server.reply(*anthropic_reply("Sure"))
    async with await opened(path) as session:
        await session.compact("Names")
        await session.prompt("Go on")
    (entry,) = compactions(session)
    assert entry["firstKeptEntryId"] == "e10"
    assert entry["summary"] == (
        "History\n\n---\n\n**Turn Context (split turn):**\n\nTurn\n\n"
        "<read-files>\nx\n</read-files>"
    )
    assert entry["details"] == {"readFiles": ["x"], "modifiedFiles": []}
    assert entry["usage"]["totalTokens"] == 90
    turn = prompt_of(server.requests[1].body)
    assert turn.startswith(
        '# Conversation\n[User]: Read a lot\n\n[Assistant tool calls]: read(path="x")'
        "\n\n[Tool result]: Axxx"
    )
    assert "[... 38001 more characters truncated]" in turn
    assert turn.endswith("Additional focus: Names")
    # The request of the split turn stays word for word, right after the summary.
    summary, request, call, result, go_on = server.requests[-1].body["messages"]
    assert request["content"][0]["text"] == "Read a lot"
    assert entry["requestEntryId"] == "e7"
    assert call["content"][0]["id"] == result["content"][0]["tool_use_id"] == "b"
    assert go_on["content"][0]["text"] == "Go on"


@pytest.mark.parametrize("has_note", [False, True])
async def test_results_that_the_model_has_not_seen_are_kept(
    server: FakeServer, tmp_path: Path, has_note: bool
) -> None:
    """Also if a note of an extension follows them. Once it has seen them, they can go."""
    image = {"type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/png"}
    huge = "y" * 100_000
    note: Any = {"customType": "note", "content": "A reminder", "display": True}

    def extension(pi: ExtensionAPI) -> None:
        async def look() -> Any:
            """Look."""
            return {"content": [text(huge), image]}

        pi.register_tool(look)

        @pi.on("turn_end")
        def end(event: Any, ctx: ExtensionContext) -> None:
            if has_note and event["toolResults"]:
                pi.send_message(note, trigger_turn=False)

    server.reply(*full(anthropic_tools(("look", {}))))
    server.reply(*anthropic_reply("The past"))
    server.reply(*anthropic_reply("This turn"))
    server.reply(*full(anthropic_reply("Seen")))
    server.reply(*anthropic_reply("All of it"))
    async with await opened(history(tmp_path), extensions=[extension]) as session:
        await session.prompt("Look at it")
        first, second = compactions(session)
        entries = {entry["id"]: entry for entry in stored(session)}
    sent = json.dumps(server.requests[3].body["messages"])
    assert huge in sent and image["data"] in sent
    assert ("A reminder" in sent) == has_note
    # What came before is summarized, so the context did get shorter.
    assert "The past" in sent and LONG not in sent
    assert entries[first["firstKeptEntryId"]]["message"]["stopReason"] == "toolUse"
    ids = list(entries)
    results = next(i for i in ids if "toolResult" == outline([entries[i]])[0])
    assert ids.index(second["firstKeptEntryId"]) > ids.index(results)


async def test_a_long_turn_keeps_one_summary(
    server: FakeServer, tmp_path: Path
) -> None:
    """The first compaction has no other part, and the next one updates its summary."""
    turn = [
        user("Read a lot"),
        answer(called("a"), stop="toolUse"),
        returned("a", text(LONG)),
        answer(called("b"), stop="toolUse"),
        returned("b", text(LONG * 2)),
    ]
    server.reply(*anthropic_reply("One"))
    async with await opened(import_session(write(tmp_path / "1", *turn))) as session:
        await session.compact()
        (first,) = compactions(session)
    context = "**Turn Context (split turn):**\n\nOne"
    files = "\n\n<read-files>\nx\n</read-files>"
    assert first["summary"] == context + files

    server.reply(*anthropic_reply("Two"))
    more = [answer(called("c"), stop="toolUse"), returned("c", text(LONG * 2))]
    keys = ("type", "summary", "firstKeptEntryId", "tokensBefore", "details")
    turn = [*turn, {key: first[key] for key in keys}, *more]
    async with await opened(import_session(write(tmp_path / "2", *turn))) as session:
        await session.compact()
        *_, second = compactions(session)
    assert second["summary"] == f"Two{files}"
    asked = prompt_of(server.requests[-1].body)
    # Without the list of files, or the model would copy it.
    assert f"<previous-summary>\n{context}\n</previous-summary>" in asked
    assert len(server.requests) == 2


async def test_summary_is_updated_with_the_files_of_the_last_one(
    server: FakeServer, tmp_path: Path
) -> None:
    write_call = {**called("w", "write"), "arguments": {"path": "x", "content": "1"}}
    old: Entry = {
        "type": "compaction",
        "summary": "Old",
        "firstKeptEntryId": "e3",
        "tokensBefore": 5,
        "details": {"readFiles": ["a", "x"], "modifiedFiles": ["b"]},
    }
    path = history(
        tmp_path,
        old,
        answer(write_call, stop="toolUse"),
        returned("w", text("Ok")),
        user([text(LONG)]),
        user([text(LONG)]),
    )
    server.reply(*anthropic_reply("New"))
    async with await opened(path) as session:
        await session.compact()
        entry = compactions(session)[-1]
        assert entry["details"] == {"readFiles": ["a"], "modifiedFiles": ["b", "x"]}
        asked = prompt_of(server.requests[0].body)
        assert "First" not in asked
        assert "[User]: Second" in asked
        assert "<previous-summary>\nOld\n</previous-summary>\n\nThe messages" in asked
        with pytest.raises(CompactionError, match="nothing to compact"):
            await session.compact()
    assert len(server.requests) == 1


async def test_kept_thinking_of_claude_is_left_out(
    server: FakeServer, tmp_path: Path
) -> None:
    """Its signature covers the messages that the summary has replaced."""
    think = {"type": "thinking", "thinking": ""}
    deltas = [
        {"type": "thinking_delta", "thinking": "Hm"},
        {"type": "signature_delta", "signature": "signed"},
    ]
    server.reply(
        full(anthropic_reply(""))[0],
        *anthropic_block(0, think, *deltas),
        *anthropic_block(
            1,
            {"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {}},
            {"type": "input_json_delta", "partial_json": '{"command": "echo hi"}'},
        ),
        *anthropic_stop("tool_use"),
    )
    server.reply(*anthropic_reply("Summary"))
    server.reply(*anthropic_reply("Sure"))
    async with await opened(history(tmp_path)) as session:
        await session.prompt("Think")
    sent = server.requests[-1].body["messages"]
    assert [block["type"] for block in sent[-2]["content"]] == ["tool_use"]
    assert "signed" not in json.dumps(sent)
    assert "signed" in json.dumps(stored(session))


async def test_kept_reasoning_of_openai_goes_along(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    """The fake server refuses an item without the reasoning that belongs to it."""
    server.reply(*responses_reply(responses_message("msg_1", "a" * 400)))
    server.reply(
        *responses_reply(responses_reasoning("rs_1"), responses_message("msg_2", "b"))
    )
    server.reply(TOO_LONG, status=400)
    server.reply(*responses_reply(responses_message("msg_3", "Summary")))
    server.reply(*responses_reply(responses_message("msg_4", "Sure")))
    async with await opened(model="openai/gpt-6-luna", settings=settings) as session:
        for prompt in ("One", "Two", "Three"):
            await session.prompt(prompt)
        assert session.messages[-1].get("stopReason") == "stop"
    kinds = [item.get("type") for item in server.requests[-1].body["input"]]
    assert "reasoning" in kinds


@pytest.mark.usefixtures("no_retries")
@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (([refusal("Bad")], 400), "Bad"),
        ((["Busy"], 503), "Busy"),
        ((anthropic_reply("Half", stop_reason="max_tokens"), 200), "cut off"),
        ((anthropic_reply(" "), 200), "empty summary"),
        ((anthropic_tools(("read", {"path": "x"})), 200), "called a tool"),
    ],
    ids=["refused", "busy", "length", "empty", "tool"],
)
async def test_failed_summary_changes_nothing(
    server: FakeServer, tmp_path: Path, reply: tuple[list[Any], int], reason: str
) -> None:
    path = history(tmp_path)
    original = path.read_bytes()
    server.reply(*reply[0], status=reply[1])
    server.reply(*anthropic_reply("Four"))
    events: list[AgentEvent] = []
    async with await opened(path) as session:
        session.subscribe(events.append)
        with pytest.raises(CompactionError, match=reason):
            await session.compact()
        check_unchanged(path, original)
        end = events[-1]
        assert end["type"] == "compaction_end"
        assert reason in end.get("errorMessage", "")
        assert "result" not in end
        await session.prompt("Fourth")
        assert session.messages[-1].get("stopReason") == "stop"
    assert begins(server)[0][1].startswith("First")


async def test_failed_summary_does_not_stop_the_prompt(
    server: FakeServer, tmp_path: Path
) -> None:
    usage = USAGE | {"totalTokens": 990_000}
    path = history(tmp_path, user("More"), answer(text("Full"), usage=usage))
    server.reply(refusal("Bad"), status=400)
    server.reply(*anthropic_reply("Sure"))
    async with await opened(path) as session:
        await session.prompt("Go on")
        assert session.messages[-1].get("stopReason") == "stop"
    assert not compactions(session)


async def test_overflow_error_stays_if_the_summary_fails(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))
    server.reply(TOO_LONG, status=400)
    server.reply(refusal("Bad"), status=400)
    async with await opened() as session:
        await session.prompt("Hi")
        await session.prompt("More")
        assert "too long" in session.messages[-1].get("errorMessage", "")
    assert outline(stored(session, 5)) == ["stop", "user", "error"]


async def test_brief_failure_of_the_summary_is_retried(
    server: FakeServer, tmp_path: Path
) -> None:
    server.reply("Busy", status=503)
    server.reply(*anthropic_reply("Summary"))
    async with await opened(history(tmp_path)) as session:
        assert (await session.compact())["summary"] == "Summary"


async def stopped(session: AgentSession, work: asyncio.Task[Any], how: str) -> None:
    ways: dict[str, tuple[Callable[[], object], type[BaseException]]] = {
        "abort": (lambda: None, CompactionError),
        "close": (lambda: None, SessionClosedError),
        "cancel": (work.cancel, asyncio.CancelledError),
    }
    act, expected = ways[how]
    act()
    if how == "abort":
        await session.abort()
    elif how == "close":
        await session.close()
    with pytest.raises(expected):
        await work


@HOW
async def test_interrupted_compaction_changes_nothing(
    server: FakeServer, tmp_path: Path, how: str
) -> None:
    path = history(tmp_path)
    original = path.read_bytes()
    barrier = Barrier()
    server.reply(*anthropic_reply("Half", barrier, "Rest"))
    events: list[AgentEvent] = []
    session = await opened(path)
    session.subscribe(events.append)
    work = asyncio.create_task(session.compact())
    await asyncio.to_thread(barrier.reached.wait, 5)
    await stopped(session, work, how)
    check_unchanged(path, original)
    assert events[-1] == {
        **{"type": "compaction_end", "reason": "manual"},
        **{"aborted": True, "willRetry": False},
    }
    await session.close()
    server.reply(*anthropic_reply("Four"))
    async with await opened(path) as session:
        await session.prompt("Fourth")
    assert begins(server)[0][1].startswith("First")


def without_usage(found: list[Entry]) -> list[str]:
    """Whether the usage has arrived when the abort comes is a matter of luck."""
    return outline([entry for entry in found if entry["type"] != "usage"])


async def test_abort_during_the_recovery_ends_the_prompt_as_aborted(
    server: FakeServer,
) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply("Hello"))
    server.reply(TOO_LONG, status=400)
    server.reply(*anthropic_reply("Half", barrier))
    async with await opened() as session:
        await session.prompt("Hi")
        work = asyncio.create_task(session.prompt("More"))
        await asyncio.to_thread(barrier.reached.wait, 5)
        await session.abort()
        await work
        server.reply(*anthropic_reply("Sure"))
        await session.prompt("Go on")
        assert session.messages[-1].get("stopReason") == "stop"
    assert without_usage(stored(session, 5)) == [
        *("stop", "user", "error", "context_edit", "aborted"),
        *("user", "stop"),
    ]


async def test_abort_during_the_first_compaction_keeps_the_prompt(
    server: FakeServer, tmp_path: Path
) -> None:
    barrier = Barrier()
    usage = USAGE | {"totalTokens": 990_000}
    path = history(tmp_path, user("More"), answer(text("Full"), usage=usage))
    server.reply(*anthropic_reply("Half", barrier))
    async with await opened(path) as session:
        work = asyncio.create_task(session.prompt("Go on"))
        await asyncio.to_thread(barrier.reached.wait, 5)
        await session.abort()
        await work
    assert without_usage(stored(session, 9)) == ["system", "user", "aborted"]
    assert len(server.requests) == 1


async def test_compaction_that_cannot_be_saved_changes_nothing(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = history(tmp_path)
    original = path.read_bytes()
    server.reply(*anthropic_reply("Summary"))
    server.reply(*anthropic_reply("Four"))
    events: list[AgentEvent] = []
    async with await opened(path) as session:
        session.subscribe(events.append)
        before = session.messages
        with monkeypatch.context() as patch:

            def fail(*_: object) -> int:
                raise OSError(28, "No space left on device")

            patch.setattr("os.write", fail)
            with pytest.raises(SessionFileError, match="No space left"):
                await session.compact()
        assert events[-1]["type"] == "compaction_end"
        assert session.messages == before
        assert path.read_bytes() == original
        await session.prompt("Fourth")
    assert not compactions(session)


async def test_failed_answer_stays_if_the_compaction_cannot_be_saved(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the summary, nothing may leave it out, also not the next save."""
    server.reply(*anthropic_reply("Hello"))
    server.reply(TOO_LONG, status=400)
    server.reply(*anthropic_reply("Summary"))
    server.reply(*anthropic_reply("Again"))
    real = os.write

    def write_most(descriptor: int, data: Any) -> int:
        if b"firstKeptEntryId" in bytes(data):
            raise OSError(28, "No space left on device")
        return real(descriptor, data)

    async with await opened() as session:
        await session.prompt("Hi")
        with monkeypatch.context() as patch:
            patch.setattr("os.write", write_most)
            with pytest.raises(SessionFileError, match="No space left"):
                await session.prompt("More")
        await session.prompt("Now")
    assert outline(stored(session, 5)) == ["stop", "user", "error", "user", "stop"]


async def test_compact_stops_a_prompt_first(server: FakeServer, tmp_path: Path) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply("Half", barrier))
    server.reply(*anthropic_reply("Summary"))
    async with await opened(history(tmp_path)) as session:
        work = asyncio.create_task(session.prompt("Fourth"))
        await asyncio.to_thread(barrier.reached.wait, 5)
        await session.compact()
        await work
    assert outline(stored(session, 7)) == ["system", "user", "aborted", "compaction"]


async def test_nothing_to_compact_is_explained(server: FakeServer) -> None:
    events: list[AgentEvent] = []
    async with await opened() as session:
        session.subscribe(events.append)
        with pytest.raises(CompactionError, match="nothing to compact"):
            await session.compact()
    # As in pi, a user interface hears of it like of any other failure.
    assert [event["type"] for event in events] == ["compaction_start", "compaction_end"]
    assert "nothing to compact" in cast(Any, events[1])["errorMessage"]
    with pytest.raises(SessionClosedError):
        await session.compact()
    assert not server.requests


@pytest.mark.parametrize("works", [True, False])
async def test_message_sent_meanwhile_is_answered_afterwards(
    server: FakeServer, tmp_path: Path, works: bool
) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply("Sum", barrier, "mary" if works else ""))
    if not works:
        server._replies[-1].status = 400
    server.reply(*anthropic_reply("Four"))
    async with await opened(history(tmp_path)) as session:
        await session.steer("Before")
        work = asyncio.create_task(session.compact())
        await asyncio.to_thread(barrier.reached.wait, 5)
        await session.follow_up("Meanwhile")
        server.reply(*anthropic_reply("Five"))
        barrier.release()
        if works:
            await work
        else:
            with pytest.raises(CompactionError):
                await work
        assert session.is_idle
        assert not session.get_follow_up_messages()
        assert session.messages[-1].get("stopReason") == "stop"
    users = [content for role, content in begins(server) if role == "user"]
    assert "Meanwhile" in users


async def test_extension_sees_cancels_and_replaces(
    server: FakeServer, tmp_path: Path
) -> None:
    answers: list[Any] = [
        {"cancel": True},
        {"compaction": {"summary": " ", "firstKeptEntryId": "e5", "tokensBefore": 1}},
        {"compaction": {"summary": "S", "firstKeptEntryId": "?", "tokensBefore": 1}},
        {"compaction": {"summary": "S"}},
        {
            "compaction": {
                **{"summary": "Mine", "firstKeptEntryId": "e5", "tokensBefore": 7},
                "details": {"by": "me"},
            }
        },
    ]
    seen: list[SessionBeforeCompactEvent] = []
    done: list[SessionCompactEvent] = []
    errors: list[ExtensionError] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_before_compact")
        def before(
            event: SessionBeforeCompactEvent, ctx: ExtensionContext
        ) -> SessionBeforeCompactResult:
            seen.append(event)
            return answers.pop(0)

        @pi.on("session_compact")
        def after(event: SessionCompactEvent, ctx: ExtensionContext) -> None:
            done.append(event)

    path = history(tmp_path)
    async with await opened(
        path, extensions=[extension], on_extension_error=errors.append
    ) as session:
        with pytest.raises(CompactionError, match="cancelled"):
            await session.compact("Names")
        assert not server.requests
        for _ in range(3):
            # A result that cannot be used is reported, and ppi writes the summary.
            server.reply(refusal("Bad"), status=400)
            with pytest.raises(CompactionError, match="Bad"):
                await session.compact()
        result = await session.compact()
        assert len(server.requests) == 3
    assert result["summary"] == "Mine"
    reasons = ["the summary is empty", "'?' is not in", "firstKeptEntryId"]
    for error, reason in zip(errors, reasons, strict=True):
        assert reason in str(error)
    event = seen[0]
    assert event.get("customInstructions") == "Names"
    assert (event["reason"], event["willRetry"]) == ("manual", False)
    assert event["preparation"]["firstKeptEntryId"] == "e3"
    assert len(event["preparation"]["messagesToSummarize"]) == 2
    assert [entry["id"] for entry in event["branchEntries"]][:2] == ["e1", "e2"]
    (entry,) = compactions(session)
    assert entry["fromHook"] is True
    assert entry["details"] == {"by": "me"}
    assert "usage" not in entry
    # As in the file, so its parent can be an entry of the audit.
    entry["parentId"] = done[0]["compactionEntry"]["parentId"]
    assert done == [
        {
            **{"type": "session_compact", "compactionEntry": entry},
            **{"fromExtension": True, "reason": "manual", "willRetry": False},
        }
    ]


@pytest.mark.parametrize("from_thread", [False, True])
async def test_extension_triggers_a_compaction(
    server: FakeServer, tmp_path: Path, from_thread: bool
) -> None:
    results: list[Any] = []
    errors: list[ExtensionError] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("agent_settled")
        def settled(event: object, ctx: ExtensionContext) -> None:
            def on_complete(result: object) -> None:
                results.append(result)
                pi.send_user_message("Go on")

            def ask() -> None:
                ctx.compact("Names", on_complete=on_complete, on_error=results.append)

            if not results:
                if from_thread:
                    threading.Thread(target=ask).start()
                else:
                    ask()

    server.reply(*anthropic_reply("Four"))
    server.reply(*anthropic_reply("Summary"))
    server.reply(*anthropic_reply("Five"))
    async with await opened(
        history(tmp_path), extensions=[extension], on_extension_error=errors.append
    ) as session:
        await session.prompt("Fourth")
        await until(lambda: len(server.requests) == 3)
        await session.wait_for_idle()
    assert not errors
    assert results[0]["summary"] == "Summary"
    assert outline(stored(session, 7)) == [
        *("system", "user", "stop", "compaction", "user", "stop")
    ]


async def test_extension_compacts_at_the_start_and_hears_of_failures(
    server: FakeServer,
) -> None:
    failures: list[PpiError] = []
    errors: list[ExtensionError] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        def start(event: object, ctx: ExtensionContext) -> None:
            def broken(error: PpiError) -> None:
                raise ValueError("Oops")

            ctx.compact(on_error=failures.append)
            ctx.compact(on_error=broken)

    server.reply(*anthropic_reply("Hello"))
    async with await opened(
        extensions=[extension], on_extension_error=errors.append
    ) as session:
        await session.prompt("Hi")
        assert session.messages[-1].get("stopReason") == "stop"
    assert "nothing to compact" in str(failures[0])
    assert "Oops" in str(errors[0])
    assert __file__ in str(errors[0])


async def test_pi_goes_on_after_a_compaction(
    server: FakeServer, tmp_path: Path, pi: tuple[Path, Path]
) -> None:
    server.reply(*full(anthropic_tools(("bash", {"command": "echo hi"}))))
    server.reply(*anthropic_reply("Our summary"))
    server.reply(*anthropic_reply("Done"))
    async with await opened(history(tmp_path)) as session:
        await session.prompt("Run it")
    assert outline(stored(session, 7)) == [
        *("system", "user", "toolUse", "toolResult", "compaction", "stop")
    ]
    ours = begins(server)
    copy = tmp_path / "copy.jsonl"
    assert session.session_file
    shutil.copy(session.session_file, copy)
    server.reply(*anthropic_reply("Welcome"))
    args = (*pi, tmp_path / "project", server, "--session", str(copy), "-p", "Pi here")
    assert await asyncio.to_thread(run_pi, *args) == "Welcome\n"
    theirs = [turn for turn in begins(server) if turn[0] != "system"]
    assert theirs[: len(ours)] == ours
    assert theirs[len(ours) :] == [("assistant", "Done"), ("user", "Pi here")]
    assert "Our summary" in json.dumps(server.requests[-1].body["messages"][:2])
    assert copy.read_bytes().startswith(session.session_file.read_bytes())


def test_command_compacts_and_says_so(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))
    assert run("-p", "Hi").returncode == 0
    replies = (
        ([TOO_LONG], 400),
        (anthropic_reply("Summary"), 200),
        (anthropic_reply("Again"), 200),
    )
    for parts, status in replies:
        server.reply(*parts, status=status)
    done = run("--continue", "-p", "More")
    assert (done.returncode, done.stdout) == (0, "Again\n")
    assert "Summarizing" in done.stderr

    for parts, status in replies:
        server.reply(*parts, status=status)
    done = run("--continue", "--mode", "json", "Even more")
    events = [json.loads(line) for line in done.stdout.splitlines()]
    (start, end) = [event for event in events if "compaction" in event["type"]]
    assert start == {"type": "compaction_start", "reason": "overflow"}
    assert (end["result"]["summary"], end["willRetry"]) == ("Summary", True)


def without_room(answer: str) -> list[Any]:
    """An answer that Anthropic cuts off because the context is full."""
    return anthropic_reply(answer, stop_reason="model_context_window_exceeded")


def at_the_limit(answer: str) -> list[Any]:
    return anthropic_reply(answer, stop_reason="max_tokens")


@pytest.mark.parametrize("cut", [without_room, at_the_limit])
async def test_answer_without_room_is_asked_for_again(
    server: FakeServer, cut: Callable[[str], list[Any]]
) -> None:
    server.reply(*anthropic_reply("Hello"))
    server.reply(*cut("Half"))
    server.reply(*anthropic_reply("Summary"))
    server.reply(*anthropic_reply("Whole"))
    async with await opened() as session:
        await session.prompt("Hi")
        await session.prompt("More")
        assert session.messages[-1].get("stopReason") == "stop"
        # Once for each request.
        server.reply(*cut("Half"))
        server.reply(*anthropic_reply("Summary"))
        server.reply(*cut("Half again"))
        await session.prompt("And more")
        assert session.messages[-1].get("stopReason") != "stop"
    assert len(server.requests) == 7
    reason = "length" if cut is at_the_limit else "error"
    assert outline(stored(session, 5)) == [
        *("stop", "user", reason, "context_edit", "compaction", "stop"),
        *("user", reason, "context_edit", "compaction", reason),
    ]


async def test_answer_at_the_models_own_limit_is_complete(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))
    parts = "".join(map(str, at_the_limit("Long")))
    server.reply(parts.replace('"output_tokens": 15', '"output_tokens": 128000'))
    async with await opened() as session:
        await session.prompt("Hi")
        await session.prompt("More")
        assert session.messages[-1].get("stopReason") == "length"
    assert len(server.requests) == 2


@pytest.mark.parametrize("works", [True, False])
async def test_overflow_right_after_a_compaction_is_recovered_once(
    server: FakeServer, tmp_path: Path, works: bool
) -> None:
    (Path.cwd() / "notes.txt").write_text("Milk")
    server.reply(*full(anthropic_tools(("read", {"path": "notes.txt"}))))
    server.reply(*anthropic_reply("First summary"))
    server.reply(TOO_LONG, status=400)
    # In the middle of the turn, so its beginning gets a summary of its own.
    server.reply(*anthropic_reply("Second summary"))
    server.reply(*anthropic_reply("Turn"))
    if works:
        server.reply(*anthropic_reply("Milk"))
    else:
        server.reply(TOO_LONG, status=400)
    async with await opened(history(tmp_path)) as session:
        await session.prompt("Read it")
        assert session.messages[-1].get("stopReason") == ("stop" if works else "error")
    found = outline(stored(session, 7))
    assert found == [
        *("system", "user", "toolUse", "toolResult", "compaction", "error"),
        *("context_edit", "compaction", "stop" if works else "error"),
    ]
    assert len(server.requests) == 6


async def test_provider_of_an_extension_recovers_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ACME_KEY", "dummy-key")
    asked: list[StreamRequest] = []

    async def stream(request: StreamRequest) -> AsyncGenerator[StreamEvent]:
        asked.append(request)
        if len(asked) == 2:
            raise ValueError("prompt is too long: 9 tokens > 8 maximum")
        yield {"type": "text_delta", "delta": f"Answer {len(asked)}"}
        yield {"type": "done", "reason": "stop"}

    async with await opened(model="acme/one", extensions=[acme(stream)]) as session:
        await session.prompt("Hi")
        await session.prompt("More")
        assert session.messages[-1].get("stopReason") == "stop"
    assert "context summarization assistant" in asked[2].system_prompt
    assert not asked[2].tools
    assert "Answer 3" in json.dumps(asked[3].messages)
    assert outline(stored(session, 5)) == [
        *("stop", "user", "error", "context_edit", "compaction", "stop")
    ]


async def test_failed_summary_is_counted_and_not_tried_again(
    server: FakeServer, tmp_path: Path
) -> None:
    usage = USAGE | {"totalTokens": 990_000}
    path = history(tmp_path, user("More"), answer(text("Full"), usage=usage))
    server.reply(*anthropic_reply(" "))
    server.reply(*full(anthropic_tools(("bash", {"command": "echo hi"}))))
    server.reply(*full(anthropic_reply("Done")))
    async with await opened(path) as session:
        before = session.usage["totalTokens"]
        await session.prompt("Go on")
        assert len(server.requests) == 3
        total = session.usage
        assert total["totalTokens"] - before == 45 + 2 * 990_020
        # The next prompt tries again.
        server.reply(*anthropic_reply("Summary"))
        server.reply(*anthropic_reply("Fine"))
        await session.prompt("Now")
        total = session.usage
    found = stored(session, 9)
    assert outline(found) == [
        *("usage", "system", "user", "toolUse", "toolResult", "stop"),
        *("compaction", "user", "stop"),
    ]
    assert found[0]["kind"] == "compaction"
    assert (found[0]["provider"], found[0]["model"]) == ("anthropic", "claude-opus-5-6")
    async with await opened(path) as session:
        assert session.usage == total


async def test_async_callbacks_are_awaited(server: FakeServer, tmp_path: Path) -> None:
    done: list[object] = []
    errors: list[ExtensionError] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        def start(event: object, ctx: ExtensionContext) -> None:
            async def complete(result: object) -> None:
                await asyncio.sleep(0)
                done.append(result)
                raise ValueError("Oops")

            ctx.compact(on_complete=complete)

    server.reply(*anthropic_reply("Summary"))
    async with await opened(
        history(tmp_path), extensions=[extension], on_extension_error=errors.append
    ):
        pass
    assert len(done) == 1
    assert "Oops" in str(errors[0])


async def test_callback_that_hangs_does_not_stop_the_end(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ppi._session.GRACE_SECONDS", 0.05)
    ended: list[bool] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("agent_settled")
        def settled(event: object, ctx: ExtensionContext) -> None:
            async def hang(error: object) -> None:
                try:
                    await asyncio.Event().wait()
                finally:
                    ended.append(True)

            ctx.compact(on_error=hang)

    server.reply(*anthropic_reply("Hello"))
    async with asyncio.timeout(5):
        async with await opened(extensions=[extension]) as session:
            await session.prompt("Hi")
            assert not session.is_idle
        await until(lambda: ended)


COMPACTS = """
def extension(pi):
    asked = []

    @pi.on("agent_settled")
    def settled(event, ctx):
        def complete(result):
            pi.send_user_message("Go on")
        if not asked:
            asked.append(1)
            ctx.compact("Names", on_complete=complete)
"""


def test_command_waits_for_a_compaction_that_an_extension_asked_for(
    server: FakeServer, tmp_path: Path
) -> None:
    save("compacts.py", COMPACTS)
    path = history(tmp_path)
    for reply in ("Four", "Summary", "Five"):
        server.reply(*anthropic_reply(reply))
    done = run("-e", "compacts.py", "--session", str(path), "-p", "Fourth")
    assert (done.returncode, done.stdout) == (0, "Four\nFive\n")
    # It is not because the conversation is long.
    assert re.search("^Summarizing the older part", done.stderr, re.MULTILINE)
    assert "is long" not in done.stderr
    assert outline(read(path))[-3:] == ["compaction", "user", "stop"]
