"""After an overflow, the request counts in what is kept, and a lost one comes back (#75).

The provider refuses a request because the window is smaller than the settings say.
The limit of the request is then half of `keepRecentTokens` as the settings have it,
not of the value that the overflow lowers it to, and the request takes its place out
of what is kept, so that the conversation still gets shorter.
"""

import json
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, Reply, anthropic_reply, anthropic_tools
from test_builtin import put
from test_cli import run
from test_compaction_request import check_pairs, request_entry, sessions
from test_compaction_settings import PRICES
from test_resume import text
from test_sessions import Entry, read

from ppi import (
    CompactionPreparation,
    CompactionReason,
    CompactionSettings,
)
from ppi._compaction import prepare
from ppi._context import projected
from ppi._models import estimated_tokens

KEY = "cot_mau"
REQUEST = f'Ghi answer.json theo mẫu {{"{KEY}": 1}}'
SETTINGS: CompactionSettings = {
    "enabled": True,
    "reserveTokens": 16384,
    "keepRecentTokens": 20000,
}
BIG = "q" * 20_000
"""About 5,000 tokens: a third of the conversation after three reads."""
CHARS = 16_000
"""About 4,000 tokens in each tool result of the real run."""
LIMIT = 17_000
"""The tokens the provider lets through: a sixth of the contextWindow in the settings."""
SAID = f"Do it: {BIG} {REQUEST}"
HUGE = "h" * 60_000
"""About 15,000 tokens: above half of keepRecentTokens."""
LATER = ["o" * 40_000] * 3
"""A turn after the first, of about 30,000 tokens, so that there is enough to summarize."""


def turn(request: str, *results: str, ids: str = "") -> Iterator[Entry]:
    """A request, then as many calls of `bash` as results. `ids` tells the turns apart."""
    yield {
        "type": "message",
        "id": f"{ids}request",
        "message": {"role": "user", "content": [text(request)], "timestamp": 1},
    }
    for index, result in enumerate(results):
        call = {
            "type": "toolCall",
            "id": f"c{ids}{index}",
            "name": "bash",
            "arguments": {},
        }
        yield {
            "type": "message",
            "id": f"{ids}a{index}",
            "message": {
                "role": "assistant",
                "content": [call],
                "stopReason": "toolUse",
                "timestamp": 1,
                "usage": {},
            },
        }
        yield {
            "type": "message",
            "id": f"{ids}r{index}",
            "message": {
                "role": "toolResult",
                "toolCallId": f"c{ids}{index}",
                "toolName": "bash",
                "content": [text(result)],
                "isError": False,
                "timestamp": 1,
            },
        }


def compacted(
    branch: list[Entry], reason: CompactionReason
) -> CompactionPreparation | None:
    settings: CompactionSettings = {**SETTINGS}
    messages = [m for _, found in projected(branch) for m in found]
    return prepare(branch, messages, reason, settings)


def size(messages: list[Any]) -> int:
    return sum(map(estimated_tokens, messages))


def tokens(branch: list[Entry]) -> int:
    return sum(size(found) for _, found in projected(branch))


def compaction_of(preparation: CompactionPreparation, id_: str = "k") -> Entry:
    return {
        "type": "compaction",
        "id": id_,
        "summary": "S",
        "firstKeptEntryId": preparation["firstKeptEntryId"],
        **(
            {"requestEntryId": preparation["requestEntryId"]}
            if preparation.get("requestEntryId")
            else {}
        ),
        "tokensBefore": 1,
    }


def first_kept(preparation: CompactionPreparation) -> str:
    return preparation["firstKeptEntryId"]


def test_script_of_the_issue() -> None:
    """The script of the issue: only the first line is lost, and it comes back later."""
    found = []
    for chars in (300, 1000, 2000, 3000, 8000):
        preparation = compacted(
            list(turn("x" * 2800, *(["o" * chars] * 3))), "overflow"
        )
        found.append(
            "kept" if preparation and preparation.get("requestEntryId") else "LOST"
        )
    assert found == ["LOST", "kept", "kept", "kept", "kept"]

    branch = list(turn("x" * 2800, *(["o" * 1000] * 3)))
    first = compacted(branch, "overflow")
    assert first is not None and first_kept(first) == "a2"
    branch.append(compaction_of(first))
    branch += list(turn("y", *LATER, ids="2"))[1:]
    later = compacted(branch, "threshold")
    assert later is not None and later["requestEntryId"] == "request"


def test_a_third_is_kept_and_more_than_half_is_left_to_the_summary() -> None:
    """The request is 700 tokens. With three results it is a third of the conversation,
    with one result it is more than half."""
    branch = list(turn("x" * 2800, *(["o" * 1000] * 3)))
    preparation = compacted(branch, "overflow")
    assert preparation is not None and preparation["requestEntryId"] == "request"
    assert preparation["firstKeptEntryId"] == "a2"
    assert preparation["isSplitTurn"]

    branch = list(turn("x" * 2800, "o" * 300))
    preparation = compacted(branch, "overflow")
    assert preparation is not None and "requestEntryId" not in preparation
    # The cut stays where it is, and the request is what the turn summary is made of.
    assert first_kept(preparation) == "a0"
    assert preparation["messagesToSummarize"] == []
    assert size(preparation["turnPrefixMessages"]) == 700


@pytest.mark.parametrize("count", [4, 6, 12])
def test_request_and_kept_part_are_at_most_half_of_the_conversation(count: int) -> None:
    """After an overflow, except for the last message with the answer that asked for it.
    The request is 700 tokens, and each answer with its result 227."""
    branch = list(turn("x" * 2800, *(["o" * 900] * count)))
    preparation = compacted(branch, "overflow")
    assert preparation is not None and preparation["requestEntryId"] == "request"
    ids = [entry["id"] for entry in branch]
    start = ids.index(first_kept(preparation))
    kept = [
        message
        for entry, found in projected(branch)
        if entry["id"] in ids[start:]
        for message in found
    ]
    request = projected(branch)[0][1]
    whole = tokens(branch)
    # The last answer with its result may be kept, whatever its size.
    last = size(kept[-2:])
    assert size([*request, *kept]) <= whole // 2 + last
    # No more of the recent part is given up than that needs.
    before = [
        message
        for entry, found in projected(branch)
        if entry["id"] in ids[start - 2 : start]
        for message in found
    ]
    assert start == 1 or size([*request, *before, *kept]) > whole // 2


@pytest.mark.parametrize("reason", ["overflow", "threshold", "manual"])
@pytest.mark.parametrize(("count", "chars"), [(2, 300), (3, 900), (6, 4000), (12, 700)])
def test_no_call_is_separated_from_its_result(
    reason: CompactionReason, count: int, chars: int
) -> None:
    """The first kept entry is never a tool result, and the turn is cut between a result
    and the answer after it, or not at all."""
    branch = list(turn("x" * 2800, *([f"o{n}{'o' * chars}" for n in range(count)])))
    preparation = compacted(branch, reason)
    if preparation is None:
        # Nothing to summarize: everything fits in what is kept.
        assert reason != "overflow" and tokens(branch) < 20000
        return
    assert first_kept(preparation).startswith("a")
    ids = [entry["id"] for entry in branch]
    assert ids[ids.index(first_kept(preparation)) - 1].startswith("r")


def test_cut_stays_if_moving_it_would_put_a_message_of_the_user_before_it() -> None:
    """The kept part begins with a turn of the user: the cut does not move into it, so
    that this message does not come to stand before an older request. The request that
    is kept is then that message itself, as before."""
    branch = [
        *turn("x" * 2800, "o" * 900, "o" * 900),
        {
            "type": "message",
            "id": "new",
            "message": {"role": "user", "content": [text("And then")], "timestamp": 2},
        },
        *list(turn("y", *(["o" * 40_000] * 3), ids="2"))[1:],
    ]
    preparation = compacted(branch, "overflow")
    assert preparation is not None and preparation["requestEntryId"] == "new"
    # The whole conversation is about 31,000 tokens, so half is 15,000: everything
    # from "And then" on does not fit, but the cut stays before that message.
    assert first_kept(preparation) == "2a2"
    assert size(preparation["messagesToSummarize"]) == 1154


@pytest.mark.parametrize("replaced", [False, True])
def test_an_edited_request_does_not_come_back_in_its_old_form(replaced: bool) -> None:
    """A `context_edit` counts, also when it lies before the last compaction."""
    branch = list(turn("h" * 20_000, *(["o" * 900] * 3)))
    first = compacted(branch, "overflow")
    assert first is not None and "requestEntryId" not in first
    replacement: Any = (
        {"role": "user", "content": [text("Replaced")], "timestamp": 1}
        if replaced
        else None
    )
    branch = [
        *branch,
        {
            "type": "context_edit",
            "id": "edit",
            "targetId": "request",
            "replacement": replacement,
        },
        compaction_of(first),
        *list(turn("y", *LATER, ids="2"))[1:],
    ]
    later = compacted(branch, "threshold")
    assert later is not None
    assert "hhhhhhhh" not in json.dumps([m for _, f in projected(branch) for m in f])
    if replaced:
        assert later["requestEntryId"] == "request"
    else:
        assert "requestEntryId" not in later


def test_after_a_new_message_of_the_user_an_old_request_does_not_come_back() -> None:
    """The user asked for something else since, so the old request stays summarized."""
    branch = list(turn("h" * 20_000, *(["o" * 900] * 3)))
    first = compacted(branch, "overflow")
    assert first is not None and "requestEntryId" not in first
    branch += [
        compaction_of(first),
        {
            "type": "message",
            "id": "new",
            "message": {
                "role": "user",
                "content": [text("Do it the other way")],
                "timestamp": 2,
            },
        },
        *list(turn("y", *LATER, ids="2"))[1:],
    ]
    later = compacted(branch, "threshold")
    assert later is not None and later["requestEntryId"] == "new"
    assert "hhhhhhhh" not in json.dumps([m for _, f in projected(branch) for m in f])


@pytest.mark.parametrize("reason", ["threshold", "manual"])
def test_threshold_and_manual_cut_as_before(reason: CompactionReason) -> None:
    """A compaction for the threshold or by `/compact` cuts where it did before: the
    cut is not moved for the request, and the kept part is about keepRecentTokens."""
    branch = list(turn("x" * 2800, *(["o" * 900] * 6)))
    assert compacted(branch, reason) is None
    branch += list(turn("y", *LATER, ids="2"))[1:]
    preparation = compacted(branch, reason)
    assert preparation is not None and first_kept(preparation) == "2a2"
    assert preparation["requestEntryId"] == "request"
    # With a huge request, the cut is the same.
    branch = list(turn(HUGE, *(["o" * 900] * 6))) + list(turn("y", *LATER, ids="2"))[1:]
    preparation = compacted(branch, reason)
    assert preparation is not None and first_kept(preparation) == "2a2"
    assert "requestEntryId" not in preparation


def test_a_request_above_half_of_keep_recent_tokens_never_comes_back() -> None:
    branch = list(turn(HUGE, *(["o" * 900] * 6)))
    first = compacted(branch, "overflow")
    assert first is not None and "requestEntryId" not in first
    branch += [compaction_of(first), *list(turn("y", *LATER, ids="2"))[1:]]
    for reason in ("overflow", "threshold", "manual"):
        later = compacted(branch, reason)
        assert later is not None and "requestEntryId" not in later


def test_a_kept_request_is_kept_as_before() -> None:
    """A request that is kept today is still kept: a small one in a long conversation.
    It takes its place out of what is kept, so the cut moves until it fits."""
    branch = list(turn("x" * 2800, *(["o" * 8000] * 3)))
    preparation = compacted(branch, "overflow")
    assert preparation is not None and preparation["requestEntryId"] == "request"
    assert first_kept(preparation) == "a2"
    kept = [m for _, f in projected(branch)[5:] for m in f]
    assert size([*projected(branch)[0][1], *kept]) <= tokens(branch) // 2
    assert size([*projected(branch)[0][1], *kept, *projected(branch)[4][1]]) > (
        tokens(branch) // 2
    )


class Refuses(FakeServer):
    """A model that reads a big file over and over, in a window smaller than the settings
    say.

    A request above `limit` tokens is refused as "prompt is too long", each time or only
    the first one (`once`). With `counted`, the answer says how long the context is, so
    that a compaction for the threshold can come. A request for a summary gets `summary`.
    The answer after `final_after` calls is "All done".
    """

    def __init__(
        self,
        final_after: int = 30,
        summary: str = "Summary",
        *,
        limit: int = LIMIT,
        once: bool = False,
        counted: bool = False,
        window: int = 1_000_000,
    ) -> None:
        super().__init__()
        self.final_after = final_after
        self.summary = summary
        self.limit = limit
        self.once = once
        self.refused = False
        self.counted = counted
        self.window = window
        self.calls = 0

    def _next_reply(self, body: dict[str, Any]) -> Reply:
        if "context summarization assistant" in json.dumps(body.get("system")):
            return Reply(tuple(anthropic_reply(self.summary)), 200, "text/event-stream")
        size = len(json.dumps(body["messages"])) // 4
        if size > self.limit and not (self.once and self.refused):
            self.refused = True
            refusal = json.dumps({"error": {"message": "prompt is too long"}})
            return Reply((refusal,), 400, "application/json")
        self.calls += 1
        parts = (
            anthropic_reply("All done")
            if self.calls > self.final_after
            else anthropic_tools(("read", {"path": "big.txt"}))
        )
        if self.counted:
            first = parts[0]
            assert isinstance(first, str)
            parts[0] = first.replace('"input_tokens": 25', f'"input_tokens": {size}')
        return Reply(tuple(parts), 200, "text/event-stream")


@pytest.fixture
def refuses(monkeypatch: pytest.MonkeyPatch) -> Iterator[Refuses]:
    with setup(monkeypatch, Refuses()) as server:
        yield server


@contextmanager
def setup(monkeypatch: pytest.MonkeyPatch, server: Refuses) -> Generator[Refuses]:
    Path("big.txt").write_text("y" * CHARS, encoding="utf-8")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
    put(
        Path.home() / ".ppi" / "settings.json",
        {
            "providers": {
                "anthropic": {
                    "baseUrl": server.url,
                    "apiKey": "$ANTHROPIC_API_KEY",
                    "models": [
                        {
                            "id": "claude-opus-5-6",
                            "contextWindow": server.window,
                            "cost": PRICES,
                        }
                    ],
                }
            },
            "compaction": {"keepRecentTokens": 20000, "reserveTokens": 16384},
        },
    )
    yield server
    server.close()


def after_overflows(server: FakeServer) -> list[dict[str, Any]]:
    """The bodies of the requests for an answer that came after a compaction."""
    found: list[dict[str, Any]] = []
    compacted = False
    for one in server.requests:
        if is_summary(one):
            compacted = True
        elif compacted:
            found.append(one.body)
    return found


def is_summary(request: Any) -> bool:
    return "context summarization assistant" in json.dumps(request.body.get("system"))


def all_texts(body: dict[str, Any]) -> list[str]:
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


def test_real_ppi_keeps_a_third_of_the_conversation_after_each_overflow(
    refuses: Refuses,
) -> None:
    """The real `ppi -p`: the request is in every request for an answer after each
    overflow, once, and the prompt ends with status 0."""
    done = run("-p", SAID)
    assert (done.returncode, done.stdout) == (0, "All done\n"), done.stderr
    assert done.stderr.count("Summarizing") >= 1
    (file,) = sessions()
    request = request_entry(file, SAID)
    entries = [entry for entry in read(file) if entry["type"] == "compaction"]
    assert entries
    for entry in entries:
        assert entry["requestEntryId"] == request["id"]
    compacted = False
    after: list[dict[str, Any]] = []
    for one in refuses.requests:
        if is_summary(one):
            compacted = True
            continue
        if compacted:
            after.append(one.body)
    assert after
    for body in after:
        assert body["messages"][1]["content"][0]["text"] == SAID
        assert sum(t.count(KEY) for t in all_texts(body)) == 1
        check_pairs(body)


def test_real_ppi_leaves_out_a_huge_request_and_brings_it_back_later(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The counter-cases with the real `ppi -p`. The provider refuses once, above the
    limit. A request of 9,000 tokens is more than half of the conversation at that
    point: it is left out, and the prompt goes on. The compaction for the threshold
    that follows brings it back. One of 14,000 tokens is above half of
    keepRecentTokens: it is left out, and never comes back."""
    for chars, back, limit in ((36_000, True, 12_000), (56_000, False, 24_000)):
        server = Refuses(
            final_after=30, limit=limit, once=True, counted=True, window=64_000
        )
        with setup(monkeypatch, server):
            said = f"Do it: {'q' * chars} {KEY}"
            done = run("-p", said)
            assert (done.returncode, done.stdout) == (0, "All done\n"), done.stderr
            assert done.stderr.count("Summarizing") >= 2
            file = sessions()[-1]
            entries = [entry for entry in read(file) if entry["type"] == "compaction"]
            assert len(entries) >= 2
            request = request_entry(file, said)
            assert [entry.get("requestEntryId") for entry in entries[1:]] == (
                [request["id"]] * (len(entries) - 1)
                if back
                else [None] * (len(entries) - 1)
            )
            # The first one follows the refusal, and leaves the request out.
            assert "requestEntryId" not in entries[0]
            first = after_overflows(server)[0]
            assert said not in json.dumps(first)
            check_pairs(first)
            later = [entry for entry in entries[1:] if "requestEntryId" in entry]
            found = [
                body for body in after_overflows(server)[1:] if said in json.dumps(body)
            ]
            assert bool(later) is back
            assert bool(found) is back
            for body in found:
                assert sum(t.count(KEY) for t in all_texts(body)) == 1
                check_pairs(body)


def note(id_: str) -> Entry:
    data = {"kind": "user_message_sent", "extension": "nudge.py", "entryId": id_}
    return {
        "type": "custom",
        "id": f"note-{id_}",
        "customType": "ppi.audit",
        "data": data,
    }


@pytest.mark.parametrize("is_reminder", [True, False])
def test_nothing_older_or_sent_takes_the_place_of_a_huge_request(
    is_reminder: bool,
) -> None:
    """Neither the reminder of an extension nor what the user asked before."""
    if is_reminder:
        reminder = next(turn("Go on", ids="n"))
        branch = [*turn(HUGE, *LATER), reminder, note("nrequest")]
    else:
        branch = [*turn("Old", "o"), *turn(HUGE, *LATER, ids="2")]
    branch += list(turn("", *LATER, ids="3"))[1:]
    first = compacted(branch, "threshold")
    assert first is not None and "requestEntryId" not in first
    branch += [compaction_of(first), *list(turn("", *LATER, ids="4"))[1:]]
    later = compacted(branch, "threshold")
    assert later is not None and "requestEntryId" not in later


@pytest.mark.parametrize("chars", [700, 900, 1000, 1300, 2000])
@pytest.mark.parametrize("count", [3, 5, 9, 20])
def test_what_is_kept_after_an_overflow_is_at_most_half(count: int, chars: int) -> None:
    """With the request, also one that an earlier compaction had left out."""
    branch = list(turn("x" * 2800, *(["o" * chars] * count)))
    lost = [
        *turn("x" * 2800, "o"),
        {"type": "compaction", "id": "k", "summary": "S", "firstKeptEntryId": "a0"},
        *list(turn("", *(["o" * chars] * count), ids="2"))[1:],
    ]
    for entries in (branch, lost):
        preparation = compacted(entries, "overflow")
        assert preparation is not None
        ids = [entry["id"] for entry in entries]
        kept = entries[ids.index(preparation["firstKeptEntryId"]) :]
        total = tokens(kept) + (700 if "requestEntryId" in preparation else 0)
        assert total <= tokens(entries) // 2 or len(kept) == 2
        assert 700 > tokens(entries) // 2 or "requestEntryId" in preparation


def test_cut_before_a_change_of_the_model_and_a_new_message() -> None:
    """The kept part begins with the user's message, although not with its entry."""
    change = {"type": "model_change", "id": "m", "provider": "a", "modelId": "b"}
    branch = [*turn("Old", *LATER), change, *turn("n" * 8000, "o" * 74_000, ids="2")]
    preparation = compacted(branch, "threshold")
    assert preparation is not None
    assert first_kept(preparation) == "m"
    assert "requestEntryId" not in preparation
