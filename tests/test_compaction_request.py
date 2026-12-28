"""The request of the user survives a compaction that cuts its turn in two (#71).

Pi summarizes it with the rest of the turn. Ppi keeps it word for word right after the
summary, because a summary may not copy a name exactly.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fake_server import (
    FakeServer,
    Reply,
    anthropic_reply,
    anthropic_tools,
)
from test_audit import audit
from test_cli import run
from test_compaction import LONG, history, opened, prompt_of, stored
from test_resume import answer, text, user, write
from test_resume import call as called
from test_resume import result as returned
from test_retry import outline
from test_sessions import Entry, read

from ppi import (
    CompactionError,
    CompactionPreparation,
    ExtensionAPI,
    ExtensionContext,
    SessionBeforeCompactEvent,
    SessionBeforeCompactResult,
    fork_session,
    import_session,
)

KEY = "khoa_mau"
REQUEST = f'Ghi answer.json theo mẫu {{"{KEY}": 1}}'
CHARS = 32_000
"""About 8,000 tokens in each tool result."""
PRICES = {"input": 1, "output": 1, "cacheRead": 0, "cacheWrite": 0}
SUMMARIZER = "context summarization assistant"


class Grow(FakeServer):
    """A model that reads a big file over and over, and counts the context it gets.

    A request for a summary gets `summary`. The answer after `final_after` calls is
    "All done", and also at the call `pause` if there is one, so that the agent settles
    in the middle of the work.
    """

    def __init__(
        self, final_after: int = 30, summary: str = "Summary", pause: int = 0
    ) -> None:
        super().__init__()
        self.calls = 0
        self.final_after = final_after
        self.pause = pause
        self.summary = summary

    def _next_reply(self, body: dict[str, Any]) -> Reply:
        if SUMMARIZER in json.dumps(body.get("system")):
            return Reply(tuple(anthropic_reply(self.summary)), 200, "text/event-stream")
        self.calls += 1
        if self.calls > self.final_after or self.calls == self.pause:
            parts = anthropic_reply("All done")
        else:
            parts = anthropic_tools(("read", {"path": "big.txt"}))
        start = parts[0]
        assert isinstance(start, str)
        size = len(json.dumps(body["messages"])) // 4
        replaced = start.replace('"input_tokens": 25', f'"input_tokens": {size}')
        return Reply((replaced, *parts[1:]), 200, "text/event-stream")


@pytest.fixture
def grow(monkeypatch: pytest.MonkeyPatch) -> Iterator[Grow]:
    """The counting server, for a model with a context window of 64,000 tokens."""
    Path("big.txt").write_text("y" * CHARS, encoding="utf-8")
    server = Grow()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
    settings = {
        "providers": {
            "anthropic": {
                "baseUrl": server.url,
                "apiKey": "$ANTHROPIC_API_KEY",
                "models": [
                    {"id": "claude-opus-5-6", "contextWindow": 64_000, "cost": PRICES}
                ],
            }
        }
    }
    path = Path.home() / ".ppi" / "settings.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(settings), encoding="utf-8")
    yield server
    server.close()


def is_summary(request: Any) -> bool:
    return SUMMARIZER in json.dumps(request.body.get("system"))


def answered(server: FakeServer) -> list[dict[str, Any]]:
    """The bodies of the requests for an answer, in order."""
    return [request.body for request in server.requests if not is_summary(request)]


def texts(body: dict[str, Any]) -> list[str]:
    """Every text of a request, in order. A tool result counts as one."""
    found: list[str] = []
    for message in body["messages"]:
        content = message["content"]
        if isinstance(content, str):
            found.append(content)
            continue
        for block in content:
            if block["type"] == "text":
                found.append(block["text"])
            elif block["type"] == "tool_result":
                inner = block["content"]
                found.append(inner if isinstance(inner, str) else json.dumps(inner))
    return found


def sessions() -> list[Path]:
    return sorted((Path.home() / ".ppi" / "sessions").rglob("*.jsonl"))


def compactions(path: Path) -> list[Entry]:
    return [entry for entry in read(path) if entry["type"] == "compaction"]


def check_pairs(body: dict[str, Any]) -> None:
    """No call is separated from its result: each result follows its answer."""
    calls = [
        block["id"]
        for message in body["messages"]
        if message["role"] == "assistant"
        for block in message["content"]
        if block["type"] == "tool_use"
    ]
    results = [
        block["tool_use_id"]
        for message in body["messages"]
        if message["role"] == "user"
        for block in message["content"]
        if block["type"] == "tool_result"
    ]
    assert calls == results
    for message, following in zip(body["messages"], body["messages"][1:], strict=False):
        ids = [
            block["id"] for block in message["content"] if block["type"] == "tool_use"
        ]
        if ids:
            assert following["role"] == "user"
            assert [b["tool_use_id"] for b in following["content"]] == ids


def request_entry(path: Path, said: str) -> Entry:
    """The message of the user with that text, as the session file has it."""
    (found,) = [
        entry
        for entry in read(path)
        if entry["type"] == "message"
        and entry["message"].get("role") == "user"
        and _text(entry["message"]["content"]) == said
    ]
    return found


def _text(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "".join(
        block.get("text", "") for block in content if isinstance(block, dict)
    )


def said(body: dict[str, Any]) -> list[str]:
    """The role of each message and its text, with a long one cut to 21 characters."""
    found = []
    for message in body["messages"]:
        text = _text(message["content"])
        found.append(f"{message['role']}: {text[:21]}")
    return found


def test_request_survives_three_compactions(grow: Grow) -> None:
    done = run("-p", REQUEST)
    assert (done.returncode, done.stdout) == (0, "All done\n"), done.stderr
    assert done.stderr.count("Summarizing") >= 3

    (file,) = sessions()
    entries = compactions(file)
    assert len(entries) >= 3
    request = request_entry(file, REQUEST)
    for entry in entries:
        assert entry["requestEntryId"] == request["id"]
        assert entry["firstKeptEntryId"] != request["id"]

    # Every request for an answer after each compaction has the summary first, then
    # the request word for word, once.
    assert len(answered(grow)) == len(grow.requests) - len(entries)
    compacted = False
    for request in grow.requests:
        if is_summary(request):
            compacted = True
            continue
        if not compacted:
            continue
        body = request.body
        assert "Summary" in body["messages"][0]["content"][0]["text"]
        assert body["messages"][1]["role"] == "user"
        assert body["messages"][1]["content"][0]["text"] == REQUEST
        assert sum(text.count(KEY) for text in texts(body)) == 1
        check_pairs(body)


def test_request_is_there_after_continue(grow: Grow) -> None:
    grow.final_after = 20
    done = run("-p", REQUEST)
    assert (done.returncode, done.stdout) == (0, "All done\n"), done.stderr
    (first,) = sessions()
    kept = compactions(first)
    assert len(kept) >= 1
    grow.requests.clear()
    grow.calls = 0
    grow.final_after = 30
    done = run("--continue", "-p", "Go on")
    assert (done.returncode, done.stdout) == (0, "All done\n"), done.stderr
    # The first request of the new process has it right after the summary.
    body = answered(grow)[0]
    assert body["messages"][0]["content"][0]["text"].startswith(
        "The conversation history before this point was compacted"
    )
    assert body["messages"][1]["content"][0]["text"] == REQUEST
    assert sum(text.count(KEY) for text in texts(body)) == 1
    for body in answered(grow):
        check_pairs(body)
    assert len(sessions()) == 1
    later = compactions(first)[len(kept) :]
    assert len(later) >= 3
    # The first one still cuts the old turn in two, the later ones the turn of "Go on".
    assert later[0]["requestEntryId"] == kept[0]["requestEntryId"]
    assert {entry["requestEntryId"] for entry in later[1:]} == {
        request_entry(first, "Go on")["id"]
    }


async def test_cut_between_turns_keeps_no_request(
    server: FakeServer, tmp_path: Path
) -> None:
    """The counter-case: the cut falls between two turns, as before."""
    path = history(tmp_path)
    server.reply(*anthropic_reply("Summary"))
    server.reply(*anthropic_reply("Four"))
    async with await opened(path) as session:
        await session.compact()
        await session.prompt("Fourth")
    (compaction,) = [
        entry for entry in stored(session) if entry["type"] == "compaction"
    ]
    assert "requestEntryId" not in compaction
    assert list(compaction)[:6] == [
        *("type", "id", "parentId", "timestamp", "summary", "firstKeptEntryId")
    ]
    sent = server.requests[-1].body["messages"]
    assert [message["role"] for message in sent] == [
        *("user", "user", "assistant", "user", "assistant", "user"),
    ]
    assert sent[1]["content"][0]["text"].startswith("Second")


async def test_custom_message_does_not_hide_the_request(
    server: FakeServer, tmp_path: Path
) -> None:
    """A notice of an extension between the request and the cut."""
    path = history(
        tmp_path,
        user("Read a lot"),
        {"type": "custom_message", "customType": "notice", "content": "Mind the time"},
        answer(called("a"), stop="toolUse"),
        returned("a", text(f"A{LONG}")),
        answer(called("b"), stop="toolUse"),
        returned("b", text(f"B{LONG}{LONG}")),
    )
    server.reply(*anthropic_reply("History"))
    server.reply(*anthropic_reply("Turn"))
    server.reply(*anthropic_reply("Sure"))
    async with await opened(path) as session:
        await session.compact()
        await session.prompt("Go on")
    (compaction,) = [
        entry for entry in stored(session) if entry["type"] == "compaction"
    ]
    assert session.session_file
    request = request_entry(session.session_file, "Read a lot")
    assert compaction["requestEntryId"] == request["id"]
    # The notice is summarized with the rest of the turn, the request is not.
    assert (
        "Mind the time" in server.requests[1].body["messages"][-1]["content"][0]["text"]
    )
    sent = server.requests[-1].body["messages"]
    assert [message["role"] for message in sent] == [
        *("user", "user", "assistant", "user", "user"),
    ]
    assert sent[1]["content"][0]["text"] == "Read a lot"
    assert "Mind the time" not in json.dumps(sent)


async def test_huge_request_is_left_to_the_summary(
    server: FakeServer, tmp_path: Path
) -> None:
    """Above half of keepRecentTokens: not kept, and the context still gets smaller."""
    huge = "h" * 60_000
    path = history(
        tmp_path,
        user([text(f"Do {huge}")]),
        answer(called("a"), stop="toolUse"),
        returned("a", text(f"A{LONG}")),
        answer(called("b"), stop="toolUse"),
        returned("b", text(f"B{LONG}{LONG}")),
    )
    server.reply(*anthropic_reply("History"))
    server.reply(*anthropic_reply("Turn"))
    server.reply(*anthropic_reply("Sure"))
    async with await opened(path) as session:
        before = len(json.dumps(session.messages))
        await session.compact()
        assert len(json.dumps(session.messages)) < before
        await session.prompt("Go on")
    assert session.session_file
    (compaction,) = [
        entry for entry in stored(session) if entry["type"] == "compaction"
    ]
    assert "requestEntryId" not in compaction
    assert "Do hhhh" in prompt_of(server.requests[1].body)
    sent = server.requests[-1].body["messages"]
    assert "hhhh" not in json.dumps(sent)
    assert "hhhh" not in json.dumps(session.messages)


OLD: Entry = {"type": "compaction", "summary": "Old", "firstKeptEntryId": "e3"}


@pytest.mark.parametrize("named", [None, "e99", "e3", "e2", "e5"])
async def test_field_that_names_no_request_loads_as_before(
    server: FakeServer, tmp_path: Path, named: str | None
) -> None:
    """No field, an unknown entry, the first kept one, an answer, or a compaction."""
    old: Entry = {**OLD, **({"requestEntryId": named} if named else {})}
    source = write(
        tmp_path / "pi.jsonl",
        user("First"),
        answer(text("One")),
        user("Second"),
        answer(text("Two")),
        old,
        user("Third"),
    )
    server.reply(*anthropic_reply("Sure"))
    async with await opened(import_session(source)) as session:
        await session.prompt("Go on")
    sent = server.requests[-1].body["messages"]
    assert said({"messages": sent}) == [
        "user: The conversation hist",
        *("user: Second", "assistant: Two", "user: Third", "user: Go on"),
    ]


async def test_edited_request_stays_edited(server: FakeServer, tmp_path: Path) -> None:
    """A `context_edit` of the request counts, also before the first kept entry."""
    replacement: Entry = {"role": "user", "content": [text("Replaced")], "timestamp": 1}
    old: Entry = {**OLD, "requestEntryId": "e1"}

    async def go_on(edit: Entry) -> list[str]:
        source = write(
            tmp_path / "pi.jsonl",
            user("First"),
            answer(text("One")),
            user("Second"),
            answer(text("Two")),
            old,
            edit,
            user("Third"),
        )
        server.reply(*anthropic_reply("Sure"))
        async with await opened(import_session(source)) as session:
            await session.prompt("Go on")
        return said({"messages": server.requests[-1].body["messages"]})

    # An edit that lies before the first kept entry, and one after it.
    assert await go_on(
        {"type": "context_edit", "targetId": "e1", "replacement": replacement}
    ) == [
        "user: The conversation hist",
        *(
            "user: Replaced",
            "user: Second",
            "assistant: Two",
            "user: Third",
            "user: Go on",
        ),
    ]
    assert await go_on(
        {"type": "context_edit", "targetId": "e1", "replacement": None}
    ) == [
        "user: The conversation hist",
        *("user: Second", "assistant: Two", "user: Third", "user: Go on"),
    ]


async def test_nothing_to_compact_but_the_request(
    server: FakeServer, tmp_path: Path
) -> None:
    path = write(
        tmp_path / "short.jsonl",
        user("Read it"),
        answer(called("a"), stop="toolUse"),
        returned("a", text(LONG + LONG + LONG)),
    )
    events: list[Any] = []
    async with await opened(import_session(path)) as session:
        session.subscribe(events.append)
        with pytest.raises(CompactionError, match="nothing to compact"):
            await session.compact()
    assert not server.requests
    assert "compaction" not in outline(stored(session))
    assert outline(stored(session))[-3:] == ["user", "toolUse", "toolResult"]


@pytest.mark.parametrize("own", [False, True])
async def test_summary_of_an_extension_keeps_the_request_too(
    server: FakeServer, tmp_path: Path, own: bool
) -> None:
    """What ppi proposed is kept. A `requestEntryId` of the extension is not its choice."""
    seen: list[CompactionPreparation] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_before_compact")
        def before(
            event: SessionBeforeCompactEvent, ctx: ExtensionContext
        ) -> SessionBeforeCompactResult:
            seen.append(event["preparation"])
            return {
                "compaction": {
                    "summary": "Mine",
                    "firstKeptEntryId": event["preparation"]["firstKeptEntryId"],
                    **({"requestEntryId": "e1"} if own else {}),
                    "tokensBefore": 7,
                }
            }

    path = history(
        tmp_path,
        user("Read a lot"),
        answer(called("a"), stop="toolUse"),
        returned("a", text(f"A{LONG}")),
        answer(called("b"), stop="toolUse"),
        returned("b", text(f"B{LONG}{LONG}")),
    )
    server.reply(*anthropic_reply("Sure"))
    async with await opened(path, extensions=[extension]) as session:
        await session.compact()
        await session.prompt("Go on")
    assert session.session_file
    request = request_entry(session.session_file, "Read a lot")
    assert seen[0]["requestEntryId"] == request["id"]
    (compaction,) = [
        entry for entry in stored(session) if entry["type"] == "compaction"
    ]
    assert compaction["summary"] == "Mine"
    assert compaction["requestEntryId"] == request["id"]
    sent = server.requests[-1].body["messages"]
    assert said({"messages": sent}) == [
        "user: The conversation hist",
        *("user: Read a lot", "assistant: ", "user: ", "user: Go on"),
    ]
    call, result = sent[2:4]
    assert call["content"][0]["id"] == result["content"][0]["tool_use_id"] == "b"


async def test_request_is_not_kept_for_another_first_kept_entry(
    server: FakeServer, tmp_path: Path
) -> None:
    """An extension that names another first kept entry gets no request kept."""
    path = history(
        tmp_path,
        user("Read a lot"),
        answer(called("a"), stop="toolUse"),
        returned("a", text(f"A{LONG}")),
        answer(called("b"), stop="toolUse"),
        returned("b", text(f"B{LONG}{LONG}")),
    )

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_before_compact")
        def before(
            event: SessionBeforeCompactEvent, ctx: ExtensionContext
        ) -> SessionBeforeCompactResult:
            # The result after the proposed cut, so more of the turn is summarized.
            entries = event["branchEntries"]
            ids = [str(e["id"]) for e in entries]
            place = ids.index(event["preparation"]["firstKeptEntryId"])
            return {
                "compaction": {
                    "summary": "Mine",
                    "firstKeptEntryId": ids[place + 1],
                    "tokensBefore": 7,
                }
            }

    server.reply(*anthropic_reply("Sure"))
    async with await opened(path, extensions=[extension]) as session:
        await session.compact()
        await session.prompt("Go on")
    (compaction,) = [
        entry for entry in stored(session) if entry["type"] == "compaction"
    ]
    assert "requestEntryId" not in compaction
    sent = server.requests[-1].body["messages"]
    assert "Read a lot" not in json.dumps(sent)
    assert said({"messages": sent}) == ["user: The conversation hist", "user: Go on"]


async def test_notice_that_is_the_first_kept_does_not_hide_the_request(
    server: FakeServer, tmp_path: Path
) -> None:
    """The cut falls right before it, and the user's turn is cut in two all the same."""
    notice = {
        "type": "custom_message",
        "customType": "notice",
        "content": f"Notice {LONG}{LONG}",
        "display": True,
    }
    path = history(
        tmp_path,
        user(REQUEST),
        answer(called("a"), stop="toolUse"),
        returned("a", text(f"A{LONG}")),
        notice,
    )
    for reply in ("History", "Sure"):
        server.reply(*anthropic_reply(reply))
    async with await opened(path) as session:
        await session.compact()
        await session.prompt("Go on")
    assert session.session_file
    (compaction,) = compactions(session.session_file)
    assert (
        compaction["requestEntryId"]
        == request_entry(session.session_file, REQUEST)["id"]
    )
    assert [REQUEST in one for one in texts(server.requests[-1].body)[:2]] == [
        False,
        True,
    ]


async def test_first_answer_after_the_compaction_keeps_its_size(
    server: FakeServer, tmp_path: Path
) -> None:
    """Only the sizes of the answers that were kept are out of date."""
    path = history(
        tmp_path,
        user(REQUEST),
        answer(called("a"), stop="toolUse"),
        returned("a", text(f"A{LONG}")),
        answer(called("b"), stop="toolUse"),
        returned("b", text(f"B{LONG}{LONG}")),
        {
            "type": "compaction",
            "summary": "Old",
            "firstKeptEntryId": "e10",
            "requestEntryId": "e7",
            "tokensBefore": 9,
        },
        answer(text("After")),
    )
    async with await opened(path) as session:
        sizes = [
            message["usage"]["totalTokens"]
            for message in session.messages
            if message["role"] == "assistant"
        ]
    assert sizes[0] == 0
    assert sizes[1] > 0


# A message that an extension sent is not the request of the user (#74).

NUDGE = "The file is still missing. Write it now."
NUDGE_PY = f"""
def extension(pi):
    sent = False

    @pi.on("agent_end")
    def once(event, ctx):
        nonlocal sent
        if not sent:
            sent = True
            pi.send_user_message({NUDGE!r}, deliver_as="followUp")
"""


def note(entry_id: str, extension: str = "nudge", **who: str) -> Entry:
    """What ppi saves right after a message of the user that an extension sent."""
    return {
        "type": "custom",
        "customType": "ppi.audit",
        "data": {
            "kind": "user_message_sent",
            "extension": extension,
            "entryId": entry_id,
            **who,
        },
    }


def said_before(path: Path, *more: Entry) -> Path:
    """A short conversation, then the entries of the turn that is cut in two."""
    return write(
        path / "pi.jsonl",
        user("First"),
        answer(text("One")),
        user("Second"),
        answer(text("Two")),
        *more,
    )


def test_reminder_of_an_extension_does_not_hide_the_request(grow: Grow) -> None:
    """The script of the issue, with the real `ppi -p -e` so that the file can be read.

    The model stops after three reads, the extension reminds it on `agent_end`, and the
    reminder is a follow-up that goes on with the work until the context is full.
    """
    grow.pause, grow.final_after = 3, 25
    Path("nudge.py").write_text(NUDGE_PY, encoding="utf-8")
    done = run("-e", "nudge.py", "-p", REQUEST)
    assert (done.returncode, done.stdout) == (0, "All done\nAll done\n"), done.stderr
    (file,) = sessions()
    request = request_entry(file, REQUEST)
    reminder = request_entry(file, NUDGE)
    entries = compactions(file)
    assert len(entries) >= 3
    assert [one for one in audit(file) if one["kind"] == "user_message_sent"] == [
        {
            "kind": "user_message_sent",
            "extension": "nudge.py",
            "event": "agent_end",
            "entryId": reminder["id"],
        }
    ]
    for entry in entries:
        assert entry["requestEntryId"] == request["id"]
        assert entry["firstKeptEntryId"] != reminder["id"]
    # Every request for an answer after the first compaction has the request word for
    # word, once, right after the summary. As in the script of the issue, most of the
    # work is done after it.
    compacted = False
    later = 0
    for one in grow.requests:
        if is_summary(one):
            compacted = True
            continue
        if not compacted:
            continue
        body = one.body
        assert body["messages"][1]["content"][0]["text"] == REQUEST
        assert sum(text.count(KEY) for text in texts(body)) == 1
        later += 1
    # Before it: three reads, the answer that ends the first run, and three more.
    assert later == len(answered(grow)) - 7
    assert later >= 15


async def test_kept_part_that_begins_with_the_reminder_keeps_the_request(
    server: FakeServer, tmp_path: Path
) -> None:
    """The second way to lose it: the reminder is the first kept entry."""
    path = said_before(
        tmp_path,
        user(REQUEST),
        answer(called("a"), stop="toolUse"),
        returned("a", text(f"A{LONG}")),
        user(NUDGE),
        note("e8"),
        answer(called("b"), stop="toolUse"),
        returned("b", text(f"B{LONG}")),
    )
    # The turn is not cut in two: only the older turns are summarized.
    for reply in ("History", "Sure"):
        server.reply(*anthropic_reply(reply))
    async with await opened(import_session(path)) as session:
        await session.compact()
        await session.prompt("Go on")
    assert session.session_file
    (compaction,) = compactions(session.session_file)
    assert (
        compaction["firstKeptEntryId"]
        == request_entry(session.session_file, NUDGE)["id"]
    )
    assert (
        compaction["requestEntryId"]
        == request_entry(session.session_file, REQUEST)["id"]
    )
    assert len(server.requests) == 2
    assert NUDGE not in json.dumps(server.requests[0].body)
    assert said({"messages": server.requests[-1].body["messages"]}) == [
        "user: The conversation hist",
        *(f"user: {REQUEST[:21]}", f"user: {NUDGE[:21]}", "assistant: "),
        *("user: ", "user: Go on"),
    ]


async def test_a_new_message_of_the_user_is_kept_from_then_on(
    server: FakeServer, tmp_path: Path
) -> None:
    path = said_before(
        tmp_path,
        user(REQUEST),
        answer(called("a"), stop="toolUse"),
        returned("a", text(f"A{LONG}")),
        user(NUDGE),
        note("e8"),
        answer(text("Still not")),
        user("Do it the other way"),
        answer(called("b"), stop="toolUse"),
        returned("b", text(f"B{LONG}{LONG}")),
    )
    for reply in ("History", "Turn", "Sure"):
        server.reply(*anthropic_reply(reply))
    async with await opened(import_session(path)) as session:
        await session.compact()
        await session.prompt("Go on")
    assert session.session_file
    (compaction,) = compactions(session.session_file)
    assert (
        compaction["requestEntryId"]
        == request_entry(session.session_file, "Do it the other way")["id"]
    )
    sent = server.requests[-1].body["messages"]
    assert sent[1]["content"][0]["text"] == "Do it the other way"
    assert REQUEST not in json.dumps(sent)
    assert NUDGE not in json.dumps(sent)


async def test_command_of_an_extension_sends_the_request(
    server: FakeServer, tmp_path: Path
) -> None:
    """The user typed the command, so its message is the request, not "First"."""
    path = said_before(
        tmp_path,
        user(NUDGE),
        note("e5", command="go"),
        answer(called("a"), stop="toolUse"),
        returned("a", text(f"A{LONG}")),
        answer(called("b"), stop="toolUse"),
        returned("b", text(f"B{LONG}")),
    )
    for reply in ("History", "Turn", "Sure"):
        server.reply(*anthropic_reply(reply))
    async with await opened(import_session(path)) as session:
        await session.compact()
        await session.prompt("Go on")
    assert session.session_file
    (compaction,) = compactions(session.session_file)
    assert (
        compaction["requestEntryId"] == request_entry(session.session_file, NUDGE)["id"]
    )
    assert said({"messages": server.requests[-1].body["messages"]})[:3] == [
        "user: The conversation hist",
        f"user: {NUDGE[:21]}",
        "assistant: ",
    ]
    # "First" is the only other message of the user, and it is summarized.
    assert "[User]: First" in prompt_of(server.requests[0].body)


async def test_only_messages_of_an_extension_keep_the_last_one(
    server: FakeServer, tmp_path: Path
) -> None:
    """A session that an extension started: then its message is the request, as before.

    No message of the user is there at all, and the cut falls right before the second
    one of the extension, so the first is kept.
    """
    path = write(
        tmp_path / "pi.jsonl",
        user("Start the work"),
        note("e1"),
        answer(called("a"), stop="toolUse"),
        returned("a", text(f"A{LONG}")),
        user(NUDGE),
        note("e5"),
        answer(called("b"), stop="toolUse"),
        returned("b", text(f"B{LONG}")),
    )
    for reply in ("History", "Sure"):
        server.reply(*anthropic_reply(reply))
    async with await opened(import_session(path)) as session:
        await session.compact()
        await session.prompt("Go on")
    assert session.session_file
    (compaction,) = compactions(session.session_file)
    assert (
        compaction["firstKeptEntryId"]
        == request_entry(session.session_file, NUDGE)["id"]
    )
    assert (
        compaction["requestEntryId"]
        == request_entry(session.session_file, "Start the work")["id"]
    )
    assert said({"messages": server.requests[-1].body["messages"]}) == [
        "user: The conversation hist",
        *("user: Start the work", f"user: {NUDGE[:21]}", "assistant: "),
        *("user: ", "user: Go on"),
    ]


async def test_huge_request_is_not_replaced_by_the_reminder(
    server: FakeServer, tmp_path: Path
) -> None:
    path = said_before(
        tmp_path,
        user([text("Do " + "h" * 60_000)]),
        answer(called("a"), stop="toolUse"),
        returned("a", text(f"A{LONG}")),
        user(NUDGE),
        note("e8"),
        answer(called("b"), stop="toolUse"),
        returned("b", text(f"B{LONG}{LONG}")),
    )
    for reply in ("History", "Turn", "Sure"):
        server.reply(*anthropic_reply(reply))
    async with await opened(import_session(path)) as session:
        await session.compact()
        await session.prompt("Go on")
    assert session.session_file
    (compaction,) = compactions(session.session_file)
    assert "requestEntryId" not in compaction
    sent = server.requests[-1].body["messages"]
    assert "hhhh" not in json.dumps(sent)
    # The reminder is left to the summary of the turn with the rest of it.
    assert NUDGE not in json.dumps(sent)
    assert NUDGE in prompt_of(server.requests[1].body)


async def test_the_same_message_is_found_after_continue_and_in_a_fork(
    server: FakeServer, tmp_path: Path
) -> None:
    """A compaction that kept the request names it, and the next one finds it again."""
    old: Entry = {
        "type": "compaction",
        "summary": "Old",
        "firstKeptEntryId": "e10",
        "requestEntryId": "e5",
        "tokensBefore": 9,
    }
    path = said_before(
        tmp_path,
        user(REQUEST),
        answer(called("a"), stop="toolUse"),
        returned("a", text(f"A{LONG}")),
        user(NUDGE),
        note("e8"),
        answer(called("b"), stop="toolUse"),
        returned("b", text(f"B{LONG}")),
        old,
        answer(called("c"), stop="toolUse"),
        returned("c", text(f"C{LONG}")),
        answer(called("d"), stop="toolUse"),
        returned("d", text(f"D{LONG}")),
    )
    source = import_session(path)
    # A copy of the file as it is now, before the next compaction.
    fork = fork_session(source)
    # After `--continue`: the next compaction finds the request again.
    for reply in ("History", "Turn", "Sure"):
        server.reply(*anthropic_reply(reply))
    async with await opened(source) as session:
        await session.compact()
        await session.prompt("Go on")
    assert session.session_file
    request = request_entry(session.session_file, REQUEST)
    (*_, again) = compactions(session.session_file)
    assert again["requestEntryId"] == request["id"]
    sent = server.requests[-1].body["messages"]
    assert [REQUEST in one for one in texts(server.requests[-1].body)[:3]] == [
        False,
        True,
        False,
    ]

    # In the fork, which has only the old compaction.
    for reply in ("History", "Turn", "And now"):
        server.reply(*anthropic_reply(reply))
    async with await opened(fork) as other:
        await other.compact()
        await other.prompt("And now")
    assert other.session_file
    (compaction, *_) = compactions(other.session_file)[-1:]
    assert (
        compaction["requestEntryId"] == request_entry(other.session_file, REQUEST)["id"]
    )
    sent = server.requests[-1].body["messages"]
    # The reminder is in the turn that is summarized, as in the first compaction.
    assert said({"messages": sent})[:3] == [
        "user: The conversation hist",
        f"user: {REQUEST[:21]}",
        "assistant: ",
    ]
    assert said({"messages": sent})[-1] == "user: And now"
