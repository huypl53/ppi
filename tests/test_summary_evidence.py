"""The summary keeps what a tool or a file said apart from what the assistant concluded.

The scenario of #91: the assistant concludes from a note in a catalog that a product is
discontinued, a tool result later shows it in stock, and the assistant retracts. On a small
model (glm-5.3-flash) the first summary wrote the wrong conclusion down as a decision,
and the next one was told to PRESERVE all of the previous summary, so it could stay. Now
a first summary is told to write what a tool or a file says as a fact with its source and
what the assistant concluded as such, and an update is told that a later message wins
over the previous summary, instead of preserving everything.
"""

from pathlib import Path

from fake_server import FakeServer, anthropic_reply
from test_audit import opened
from test_compaction import LONG, history
from test_resume import answer, text, user
from test_resume import call as called
from test_resume import result as returned
from test_summary_instructions import FOCUS, instructor, summary_requests

RULES = "Rules of evidence"
LATER = "the later message wins"
CONCLUSION = "A conclusion of the assistant is not a fact"
OLD_PRESERVE = "PRESERVE all existing information"


async def test_first_summary_separates_facts_from_conclusions(
    server: FakeServer, tmp_path: Path
) -> None:
    """A first summary is told what a fact is and what a conclusion is."""
    server.reply(*anthropic_reply("Summary"))
    async with await opened(session_file=history(tmp_path)) as session:
        await session.compact()
    (asked,) = summary_requests(server)
    assert "<previous-summary>" not in asked
    assert RULES in asked
    assert "with its source" in asked
    # The rules come after the format, so the model has it before the rules.
    assert asked.index("## Critical Context") < asked.index(RULES)
    assert OLD_PRESERVE not in asked


async def test_update_lets_the_later_message_win(
    server: FakeServer, tmp_path: Path
) -> None:
    """A second summary is told to follow the later message over the earlier summary."""
    old = {
        "type": "compaction",
        "summary": "Old",
        "firstKeptEntryId": "e3",
        "tokensBefore": 5,
        "details": {"readFiles": [], "modifiedFiles": []},
    }
    write_call = {**called("w", "write"), "arguments": {"path": "x", "content": "1"}}
    path = history(
        tmp_path,
        old,
        answer(write_call, stop="toolUse"),
        returned("w", text("Ok")),
        user([text(LONG)]),
        user([text(LONG)]),
    )
    server.reply(*anthropic_reply("New"))
    async with await opened(session_file=path) as session:
        await session.compact()
    (asked,) = summary_requests(server)
    assert "<previous-summary>\nOld\n</previous-summary>\n\nThe messages" in asked
    # The rules of an update come first, as its rules, and say what wins.
    assert "Do not keep both" in asked
    assert CONCLUSION in asked
    assert asked.index(CONCLUSION) < asked.index("## Goal")
    # What made a wrong conclusion stay: it is gone.
    assert OLD_PRESERVE not in asked
    # The rules of a first summary are not repeated here.
    assert RULES not in asked


async def test_the_rules_come_before_what_a_handler_adds(
    server: FakeServer, tmp_path: Path
) -> None:
    """`Additional focus:` stays the last thing, as in #91."""
    server.reply(*anthropic_reply("Summary"))
    async with await opened(
        instructor("Names"), session_file=history(tmp_path)
    ) as session:
        await session.compact()
    (asked,) = summary_requests(server)
    assert asked.index(RULES) < asked.index(FOCUS)
    assert asked.endswith(FOCUS + "Names")


async def test_the_turn_of_a_split_turn_has_no_rules(
    server: FakeServer, tmp_path: Path
) -> None:
    """The counter-case: the checkpoint of a split turn summarizes earlier messages of
    the same turn, where nothing was concluded for long. It is asked as before."""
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
    async with await opened(session_file=path) as session:
        await session.compact()
        await session.prompt("Go on")
    first, second = summary_requests(server)
    assert RULES in first
    assert second.startswith("# Conversation\n")
    assert RULES not in second
    assert LATER not in second
    assert "Only summarize information explicitly present above" in second
