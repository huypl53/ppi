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
    "All done".
    """

    def __init__(self, final_after: int = 30, summary: str = "Summary") -> None:
        super().__init__()
        self.calls = 0
        self.final_after = final_after
        self.summary = summary

    def _next_reply(self, body: dict[str, Any]) -> Reply:
        if SUMMARIZER in json.dumps(body.get("system")):
            return Reply(tuple(anthropic_reply(self.summary)), 200, "text/event-stream")
        self.calls += 1
        if self.calls > self.final_after:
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
