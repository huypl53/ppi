"""The todo list that grows and is reworded item by item: `update` with `text` and `note`,
`add`, and what survives continue, fork, reload and a repeated whole list."""

import json
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, anthropic_reply, anthropic_tools
from test_builtin import entries
from test_cli import run
from test_compaction import history
from test_extension_ui import User
from test_interactive import opened
from test_resume import conversation
from test_todo import (
    COMPACTED,
    NAME,
    STALE,
    reminders,
    started,
    text_of,
    todo,
)

from ppi import fork_session, latest_session

EDIT = ("write", {"path": "made", "content": "x"})


def update(*changes: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    return "todo", {"update": list(changes)}


def add(*items: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    return "todo", {"add": list(items)}


def says(server: FakeServer, *texts: str) -> None:
    for text in texts:
        server.reply(*anthropic_reply(text))


def tools(server: FakeServer, *calls: tuple[str, dict[str, Any]]) -> None:
    server.reply(*anthropic_tools(*calls))


def results(session: Any) -> list[Any]:
    return [m for m in session.messages if m["role"] == "toolResult"]


def both(changes: list[dict[str, Any]], new: list[dict[str, Any]]) -> dict[str, Any]:
    return {"update": changes, "add": new}


async def test_update_rewords_and_annotates_and_add_places(server: FakeServer) -> None:
    user = User()
    tools(server, todo(("Read", "done"), ("Fix", "in_progress"), ("Test", "pending")))
    # One call: reword, annotate and finish 2; add one at the end and one after 1.
    tools(
        server,
        (
            "todo",
            both(
                [
                    {
                        "id": 2,
                        "status": "done",
                        "text": "Fix the loop",
                        "note": "14 of 14 agree, out/check.txt",
                    }
                ],
                [{"text": "Write docs"}, {"text": "Type it", "after": 1}],
            ),
        ),
    )
    # The old ids still work in the next call.
    tools(server, update({"id": 3, "status": "in_progress"}))
    says(server, "Ok")
    async with await started(ui=user) as session:
        await session.prompt("Go")
        _first, second, third = results(session)[:3]
        await session.prompt("/todos")
    assert third["details"] == {
        "todos": [
            {"text": "Read", "status": "done"},
            {
                "text": "Fix the loop",
                "status": "done",
                "note": "14 of 14 agree, out/check.txt",
            },
            {"text": "Test", "status": "in_progress"},
            {"text": "Write docs", "status": "pending"},
            {"text": "Type it", "status": "pending", "after": 1},
        ]
    }
    # The numbers stay: an added item comes last, and only what is shown is sorted.
    assert text_of(second) == (
        "2/5 done\n3. [ ] Test\n4. [ ] Write docs\n5. [ ] Type it"
    )
    assert user.seen[-2:] == [
        ("todo", "Todo 2/5 done: Test"),
        (
            "info",
            "1. [x] Read\n5. [ ] Type it\n2. [x] Fix the loop — 14 of 14 agree, "
            "out/check.txt\n3. [ ] Test (in_progress)\n4. [ ] Write docs\n2/5 done: Test",
        ),
    ]


async def test_the_notes_reach_the_model_after_a_compaction(
    server: FakeServer, tmp_path: Path
) -> None:
    tools(server, todo(("Read", "done"), ("Fix", "pending"), ("Ask", "blocked")))
    tools(
        server,
        update(
            {"id": 2, "status": "done", "note": "2 of 2 pass, out/test.txt"},
            {"id": 3, "note": "needs the key"},
        ),
    )
    says(server, "Which one?", "Summary", "Sure?")
    async with await started(session_file=history(tmp_path)) as session:
        await session.prompt("Go")
        await session.compact()
        await session.prompt("Fix")
        assert reminders(session.messages) == [COMPACTED]
    *_, note, prompt = [text for _, *texts in conversation(server) for text in texts]
    assert "3. [ ] Ask (blocked) — needs the key" in note
    assert "Finished, with what came of it:" in note
    assert "2. [x] Fix — 2 of 2 pass, out/test.txt" in note
    assert "Read" not in note
    assert prompt == "Fix"


async def test_notes_and_places_survive_a_continued_session(server: FakeServer) -> None:
    tools(
        server,
        todo(("Read", "done"), ("Fix", "pending")),
        update({"id": 2, "status": "done", "note": "proof in a.txt"}),
        add({"text": "More", "after": 1}),
    )
    says(server, "Ok?")
    async with await started() as session:
        await session.prompt("First")
        path = session.session_file
    assert path
    assert results(session)[-1]["details"] == {
        "todos": [
            {"text": "Read", "status": "done"},
            {"text": "Fix", "status": "done", "note": "proof in a.txt"},
            {"text": "More", "status": "pending", "after": 1},
        ]
    }
    # Continued: the list is the one that was saved, with its notes and places.
    tools(server, add({"text": "Last"}))
    says(server, "Ok")
    user = User()
    async with await started(session_file=path, ui=user) as session:
        await session.prompt("Next")
        await session.prompt("/todos")
    assert results(session)[-1]["details"] == {
        "todos": [
            {"text": "Read", "status": "done"},
            {"text": "Fix", "status": "done", "note": "proof in a.txt"},
            {"text": "More", "status": "pending", "after": 1},
            {"text": "Last", "status": "pending"},
        ]
    }
    assert user.seen[-1] == (
        "info",
        "1. [x] Read\n3. [ ] More\n2. [x] Fix — proof in a.txt\n4. [ ] Last\n2/4 done",
    )


async def test_a_session_of_0_4_1_goes_on_with_update_and_add(
    server: FakeServer,
) -> None:
    user = User()
    tools(server, todo(("Read", "done"), ("Fix", "pending")))
    says(server, "Ok")
    async with await started() as session:
        await session.prompt("First")
        path = session.session_file
    assert path
    # What 0.4.1 wrote has items without note or after.
    lines = path.read_text("utf-8").splitlines()
    assert any('"details"' in line and '"after"' not in line for line in lines)
    tools(server, update({"id": 2, "status": "done", "note": "ok"}))
    tools(server, add({"text": "More"}))
    says(server, "Ok")
    async with await started(session_file=path, ui=user) as session:
        await session.prompt("Second")
        await session.prompt("/todos")
    first, second = results(session)[1:3]
    assert first["isError"] is False
    assert second["isError"] is False
    assert second["details"] == {
        "todos": [
            {"text": "Read", "status": "done"},
            {"text": "Fix", "status": "done", "note": "ok"},
            {"text": "More", "status": "pending"},
        ]
    }
    assert user.seen[-1] == (
        "info",
        "1. [x] Read\n2. [x] Fix — ok\n3. [ ] More\n2/3 done",
    )


@pytest.mark.parametrize(
    "bad",
    [
        update({"id": 2}),
        update({"id": 9, "status": "done"}),
        ("todo", {"add": [{"text": "A", "after": 9}]}),
        ("todo", {"add": [{"text": " ", "status": "done"}]}),
        ("todo", {"todos": [], "add": [{"text": "A"}]}),
        # The schema refuses these before the tool runs.
        add({"text": "A", "status": "started"}),
        ("todo", {"add": "A"}),
        ("todo", {"add": [{"text": "A", "after": "one"}]}),
    ],
    ids=[
        "no-field",
        "unknown-id",
        "unknown-after",
        "empty-text",
        "todos-with-add",
        "bad-status",
        "add-not-a-list",
        "after-not-a-number",
    ],
)
async def test_a_wrong_call_changes_nothing(
    server: FakeServer, bad: tuple[str, dict[str, Any]]
) -> None:
    user = User()
    tools(server, todo(("Read", "done"), ("Fix", "pending")))
    tools(server, bad)
    says(server, "Ok")
    async with await started(ui=user) as session:
        await session.prompt("Go")
        last = results(session)[-1]
        assert last["isError"]
        await session.prompt("/todos")
    assert "details" not in last
    assert user.seen[-1] == ("info", "1. [x] Read\n2. [ ] Fix\n1/2 done")


async def test_the_whole_list_again_keeps_the_notes_of_items_with_the_same_text(
    server: FakeServer,
) -> None:
    user = User()
    tools(
        server,
        todo(("Read", "done"), ("Fix", "pending")),
        update({"id": 2, "status": "done", "note": "all 12 pass, t.py"}),
        todo(("Read", "done"), ("Fix", "done")),
    )
    says(server, "Ok")
    async with await started(ui=user) as session:
        await session.prompt("Go")
        await session.prompt("/todos")
    assert results(session)[-1]["details"] == {
        "todos": [
            {"text": "Read", "status": "done"},
            {"text": "Fix", "status": "done", "note": "all 12 pass, t.py"},
        ]
    }
    assert "2. [x] Fix — all 12 pass, t.py" in user.seen[-1][1]
    assert user.seen[-1][1].endswith("2/2 done")


def test_print_mode_shows_the_short_results_in_the_session(server: FakeServer) -> None:
    tools(
        server,
        todo(("Read", "done"), ("Fix", "pending")),
        update({"id": 2, "status": "done", "note": "ok"}),
    )
    says(server, "Which one next?")
    result = run("-e", NAME, "-p", "Go")
    assert (result.returncode, result.stdout, result.stderr) == (
        0,
        "Which one next?\n",
        "",
    )
    latest = latest_session()
    assert latest
    results_ = [
        entry["message"]
        for entry in entries(latest.path)
        if entry.get("message", {}).get("role") == "toolResult"
    ]
    assert [r["isError"] for r in results_] == [False, False]
    assert results_[1]["details"] == {
        "todos": [
            {"text": "Read", "status": "done"},
            {"text": "Fix", "status": "done", "note": "ok"},
        ]
    }


async def test_an_empty_note_takes_the_note_away(server: FakeServer) -> None:
    user = User()
    tools(
        server,
        todo(("Fix", "pending")),
        update({"id": 1, "note": "first try"}),
        update({"id": 1, "note": ""}),
    )
    says(server, "Ok")
    async with await started(ui=user) as session:
        await session.prompt("Go")
        second, third = results(session)[1:]
        await session.prompt("/todos")
    assert second["details"]["todos"][0]["note"] == "first try"
    # A note alone changes an item, and an empty one leaves none behind.
    assert third["details"] == {"todos": [{"text": "Fix", "status": "pending"}]}
    assert user.seen[-1] == ("info", "1. [ ] Fix\n0/1 done")


async def test_add_without_a_list_makes_one_and_after_names_an_item_of_the_same_add(
    server: FakeServer,
) -> None:
    user = User()
    tools(
        server,
        add({"text": "Read", "status": "done"}, {"text": "Fix", "after": 1}),
    )
    says(server, "Ok")
    async with await started(ui=user) as session:
        await session.prompt("Go")
        await session.prompt("/todos")
    assert results(session)[-1]["details"] == {
        "todos": [
            {"text": "Read", "status": "done"},
            {"text": "Fix", "status": "pending", "after": 1},
        ]
    }
    assert text_of(results(session)[-1]) == "1/2 done\n2. [ ] Fix"
    assert user.seen[-2:] == [
        ("todo", "Todo 1/2 done"),
        ("info", "1. [x] Read\n2. [ ] Fix\n1/2 done"),
    ]


async def test_add_places_an_item_behind_those_put_there_earlier(
    server: FakeServer,
) -> None:
    user = User()
    tools(
        server,
        todo(("Read", "pending"), ("Last", "pending")),
        add({"text": "First put", "after": 1}),
        add({"text": "Second put", "after": 1}),
    )
    says(server, "Ok")
    async with await started(ui=user) as session:
        await session.prompt("Go")
        await session.prompt("/todos")
    assert [item["text"] for item in results(session)[-1]["details"]["todos"]] == [
        "Read",
        "Last",
        "First put",
        "Second put",
    ]
    assert text_of(results(session)[-1]) == (
        "0/4 done\n1. [ ] Read\n3. [ ] First put\n4. [ ] Second put\n2. [ ] Last"
    )
    assert user.seen[-1] == (
        "info",
        "1. [ ] Read\n3. [ ] First put\n4. [ ] Second put\n2. [ ] Last\n0/4 done",
    )


async def test_fork_and_reload_keep_notes_and_places(server: FakeServer) -> None:
    tools(
        server,
        todo(("Read", "done"), ("Fix", "pending")),
        update({"id": 2, "status": "done", "note": "proof in a.txt"}),
        add({"text": "More", "after": 1}),
    )
    says(server, "Ok?", "Sure?")
    async with await started() as session:
        await session.prompt("First")
        await session.prompt("Second")
        path = session.session_file
    assert path
    lines = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    said = [e["id"] for e in lines if e.get("message", {}).get("role") == "user"]
    first, last = said[0], said[-1]

    async def listed(file: Path | None, *, reload: bool = False) -> str:
        user = User()
        tools(server, add({"text": "Last"}))
        says(server, "Ok")
        async with await started(session_file=file, ui=user) as session:
            if reload:
                user.seen.clear()
                await session.reload()
            await session.prompt("Next")
            await session.prompt("/todos")
        shown = results(session)[-1]["details"]["todos"]
        assert [item["text"] for item in shown] == ["Read", "Fix", "More", "Last"]
        assert shown[1]["note"] == "proof in a.txt"
        assert shown[2]["after"] == 1
        return user.seen[-1][1]

    # The forks are copies of the file as it is now, before any of them goes on.
    empty = fork_session(path, first)
    whole, part = fork_session(path), fork_session(path, last)
    reloaded = await listed(path, reload=True)
    continued = await listed(whole)
    forked = await listed(part)
    assert continued == forked == reloaded
    assert continued == (
        "1. [x] Read\n3. [ ] More\n2. [x] Fix — proof in a.txt\n4. [ ] Last\n2/4 done"
    )
    # A fork from before the list has none, so add makes a new one there.
    user = User()
    tools(server, add({"text": "Last"}))
    says(server, "Ok")
    async with await started(session_file=empty, ui=user) as session:
        await session.prompt("Next")
        await session.prompt("/todos")
    assert user.seen[-1] == ("info", "1. [ ] Last\n0/1 done")


async def test_the_whole_list_drops_after(server: FakeServer) -> None:
    user = User()
    tools(
        server,
        todo(("Read", "pending"), ("Last", "pending")),
        add({"text": "Between", "after": 1}),
        todo(("Read", "pending"), ("Between", "pending"), ("Last", "pending")),
    )
    says(server, "Ok")
    async with await started(ui=user) as session:
        await session.prompt("Go")
        await session.prompt("/todos")
    assert results(session)[-1]["details"] == {
        "todos": [
            {"text": "Read", "status": "pending"},
            {"text": "Between", "status": "pending"},
            {"text": "Last", "status": "pending"},
        ]
    }
    assert user.seen[-1] == (
        "info",
        "1. [ ] Read\n2. [ ] Between\n3. [ ] Last\n0/3 done",
    )


async def test_reminders_show_the_notes_of_unfinished_items(server: FakeServer) -> None:
    tools(
        server,
        todo(("Read", "done"), ("Fix", "pending"), ("Ask", "blocked")),
        update(
            {"id": 2, "note": "fails on macOS only"}, {"id": 3, "note": "needs a key"}
        ),
    )
    tools(server, *[EDIT] * 12)
    says(server, "Ok?", "No")
    async with await started() as session:
        await session.prompt("Go")
        sent = [m for m in session.messages if m["role"] == "custom"]
        assert reminders(session.messages) == [STALE]
        tools(server, update({"id": 2, "status": "in_progress"}))
        await session.prompt("Go on")
        second = [m for m in session.messages if m["role"] == "custom"][1]
    text = text_of(sent[0])
    assert (
        "2. [ ] Fix — fails on macOS only\n3. [ ] Ask (blocked) — needs a key" in text
    )
    assert "Read" not in text
    # The reminder that makes it go on has the notes too. A blocked item is not
    # something to go on with, so it is not in that one.
    assert "2. [ ] Fix — fails on macOS only" in text_of(second)
    assert "Ask" not in text_of(second)
    result = [m for m in session.messages if m["role"] == "toolResult"][-1]
    assert text_of(result) == (
        "1/3 done: Fix\n2. [ ] Fix (in_progress) — fails on macOS only\n"
        "3. [ ] Ask (blocked) — needs a key"
    )


async def test_after_a_compaction_at_most_twenty_finished_notes(
    server: FakeServer, tmp_path: Path
) -> None:
    items = todo(*[(f"Step {i}", "done") for i in range(1, 26)], ("Last", "pending"))
    tools(server, items)
    tools(
        server,
        update(*[{"id": i, "note": f"note {i}"} for i in range(1, 26)]),
    )
    says(server, "Which one?", "Summary", "Sure?")
    async with await started(session_file=history(tmp_path)) as session:
        await session.prompt("Go")
        await session.compact()
        await session.prompt("Fix")
        assert reminders(session.messages) == [COMPACTED]
    *_, note, _prompt = [text for _, *texts in conversation(server) for text in texts]
    assert note.count(" — note ") == 20
    assert "6. [x] Step 6 — note 6" in note
    assert "Step 5" not in note
    assert "(5 more)" not in note  # the limit is a cut, not a count
    assert "26. [ ] Last" in note


async def test_a_long_note_is_cut_in_a_reminder(server: FakeServer) -> None:
    tools(
        server,
        todo(("Fix", "in_progress")),
        update({"id": 1, "note": "n" * 300}),
    )
    tools(server, *[EDIT] * 12)
    says(server, "Ok?")
    async with await started() as session:
        await session.prompt("Go")
        (sent,) = [m for m in session.messages if m["role"] == "custom"]
    text = text_of(sent)
    assert "n" * 199 + "…" in text
    assert "n" * 200 not in text
    # The list itself keeps the whole note.
    (saved,) = [m for m in results(session) if m["toolName"] == "todo"][-1:]
    assert saved["details"]["todos"][0]["note"] == "n" * 300


@pytest.mark.parametrize(
    ("bad", "said"),
    [
        (update({"id": 2}), "Send at least one of them"),
        (update({"id": 9, "status": "done"}), "There is no item 9, only 1 to 2"),
        # An id that is not there with a text is a step meant as a new one: the error
        # names add, which gives the next number itself. Without a text it does not.
        (
            update(
                {"id": 5, "text": "Write bad rows to bad.txt", "status": "in_progress"}
            ),
            'send add with its text, such as {"add": [{"text": "Run the suite"}]}; '
            "add gives it the next number itself",
        ),
        (add({"text": "A", "after": 9}), "there is no item with that number"),
        (add({"text": " ", "status": "done"}), "needs a text with a letter or a sign"),
        (
            add({"text": "A", "colour": "red"}),
            "takes only text, status, note and after",
        ),
        (("todo", {"todos": [], "add": [{"text": "A"}]}), "Send either todos"),
        (
            ("todo", {"update": [{"id": 2, "status": "done", "text": " "}]}),
            "empty text",
        ),
    ],
)
async def test_a_wrong_call_says_what_to_do(
    server: FakeServer, bad: tuple[str, dict[str, Any]], said: str
) -> None:
    tools(server, todo(("Read", "done"), ("Fix", "pending")))
    tools(server, bad)
    says(server, "Ok")
    async with await started() as session:
        await session.prompt("Go")
        last = results(session)[-1]
    assert last["isError"]
    assert said in text_of(last), text_of(last)
    assert "has not changed" in text_of(last)
    # And the next request still has the list as it was.
    turns = server.requests[-1].body["messages"]
    assert json.dumps(todo(("Read", "done"), ("Fix", "pending"))[1]) in json.dumps(
        turns
    )


async def test_the_valid_part_of_a_wrong_add_changes_nothing(
    server: FakeServer,
) -> None:
    tools(server, todo(("Read", "done"), ("Fix", "pending")))
    tools(
        server,
        (
            "todo",
            both(
                [{"id": 2, "status": "done"}],
                [{"text": "Fine"}, {"text": "Bad", "after": 9}],
            ),
        ),
    )
    says(server, "Ok")
    async with await started() as session:
        await session.prompt("Go")
        last = results(session)[-1]
    assert last["isError"]
    assert "details" not in last
    # What the model reads back is the error, and the list as it was.
    assert "has not changed" in text_of(last)
    turns = server.requests[-1].body["messages"]
    assert json.dumps(todo(("Read", "done"), ("Fix", "pending"))[1]) in json.dumps(
        turns
    )
    assert json.dumps(todo(("Read", "done"), ("Fix", "done"))[1]) not in json.dumps(
        turns
    )


def test_todos_shows_the_notes_and_the_order_on_the_screen(server: FakeServer) -> None:
    tools(
        server,
        todo(("Read", "done"), ("Fix", "in_progress"), ("Test", "pending")),
        (
            "todo",
            both(
                [
                    {
                        "id": 2,
                        "status": "done",
                        "text": "Fix the loop",
                        "note": "14 of 14 agree",
                    }
                ],
                [{"text": "Write docs"}, {"text": "Type it", "after": 1}],
            ),
        ),
    )
    says(server, "Which one?")
    with opened("-e", NAME) as window:
        window.resize(100, 40)
        window.send("Go")
        window.wait("Which one?")
        # The result of the tool has the unfinished items, in the order of their numbers.
        window.wait(lambda text: "5. [ ] Type it" in text)
        window.wait_until_idle()
        assert "  4. [ ] Write docs\n  5. [ ] Type it" in window.text
        window.send("/todos")
        window.wait(lambda text: text.count("14 of 14 agree") == 2)
        shown = window.text[window.text.index("1. [x] Read") :]
        # Only what is shown is sorted: the numbers stay those of the whole list.
        assert (
            "1. [x] Read\n5. [ ] Type it\n2. [x] Fix the loop — 14 of 14 agree" in shown
        )
        assert "3. [ ] Test\n4. [ ] Write docs\n2/5 done" in shown
        window.send("/reload")
        window.wait("Loaded")
        window.wait("Todo 2/5 done")
        window.send("/todos")
        window.wait(lambda text: text.count("14 of 14 agree") == 3)


async def test_todos_shows_a_dropped_item_with_its_number_and_note(
    server: FakeServer,
) -> None:
    user = User()
    tools(
        server,
        todo(("Read", "done"), ("Fix", "pending"), ("Ask", "pending")),
        update({"id": 3, "status": "dropped", "note": "not wanted"}),
        add({"text": "Retry", "after": 3}),
    )
    says(server, "Ok")
    async with await started(ui=user) as session:
        await session.prompt("Go")
        await session.prompt("/todos")
    assert user.seen[-1] == (
        "info",
        "1. [x] Read\n2. [ ] Fix\n3. [-] Ask (dropped) — not wanted\n"
        "4. [ ] Retry\n1/3 done",
    )


# Dropping an item: the second part of the decision


async def test_drop_an_item_and_update_a_later_one_by_its_old_number(
    server: FakeServer,
) -> None:
    user = User()
    tools(
        server,
        todo(("Read", "done"), ("Write test", "pending"), ("Fix loop", "pending")),
        update({"id": 2, "status": "dropped", "note": "the user does not want it"}),
        update({"id": 3, "status": "in_progress"}),
    )
    says(server, "Ok")
    async with await started(ui=user) as session:
        await session.prompt("Go")
        first, second, third = results(session)[:3]
        await session.prompt("/todos")
    assert second["details"]["todos"] == [
        {"text": "Read", "status": "done"},
        {
            "text": "Write test",
            "status": "dropped",
            "note": "the user does not want it",
        },
        {"text": "Fix loop", "status": "pending"},
    ]
    # The later item keeps its number.
    assert text_of(third) == "1/2 done: Fix loop\n3. [ ] Fix loop (in_progress)"
    assert user.seen[-2:] == [
        ("todo", "Todo 1/2 done: Fix loop"),
        (
            "info",
            "1. [x] Read\n2. [-] Write test (dropped) — the user does not want it\n"
            "3. [ ] Fix loop (in_progress)\n1/2 done: Fix loop",
        ),
    ]


async def test_dropping_the_last_unfinished_item_stops_the_reminders(
    server: FakeServer,
) -> None:
    tools(server, todo(("Read", "done"), ("Fix", "in_progress")))
    tools(server, update({"id": 2, "status": "dropped"}))
    tools(server, *[EDIT] * 12)
    says(server, "Ok?")
    async with await started() as session:
        await session.prompt("Go")
        assert reminders(session.messages) == []


async def test_a_list_that_is_all_done_or_dropped_is_finished(
    server: FakeServer,
) -> None:
    tools(
        server,
        todo(("Read", "done"), ("Fix", "dropped"), ("Test", "pending")),
        update({"id": 3, "status": "dropped"}),
    )
    tools(server, *[EDIT] * 12)
    says(server, "Ok?", "Sure?")
    async with await started() as session:
        await session.prompt("Go")
        # No reminder: the list is finished, so it does not count for the prompt.
        assert reminders(session.messages) == []
        await session.prompt("More")
    assert len(server.requests) == 4


async def test_dropped_items_stay_out_of_the_result_and_reminders(
    server: FakeServer,
) -> None:
    tools(
        server,
        todo(("Read", "done"), ("Fix", "pending"), ("Ask", "blocked")),
        update({"id": 3, "status": "dropped", "note": "no answer needed"}),
    )
    tools(server, *[EDIT] * 12)
    says(server, "Ok?")
    async with await started() as session:
        await session.prompt("Go")
        (result,) = [m for m in results(session) if m["toolName"] == "todo"][-1:]
        (sent,) = [m for m in session.messages if m["role"] == "custom"]
    assert text_of(result) == "1/2 done\n2. [ ] Fix"
    assert "3. [ ] Ask" not in text_of(sent)
    assert "Ask" in json.dumps(result["details"])


async def test_no_note_of_a_dropped_item_after_a_compaction(
    server: FakeServer, tmp_path: Path
) -> None:
    tools(
        server,
        todo(("Read", "done"), ("Write", "pending"), ("Ask", "pending")),
        update(
            {"id": 1, "note": "issue-96.md"},
            {"id": 2, "status": "dropped", "note": "not wanted"},
        ),
    )
    says(server, "Which one?", "Summary", "Sure?")
    async with await started(session_file=history(tmp_path)) as session:
        await session.prompt("Go")
        await session.compact()
        await session.prompt("Write")
        assert reminders(session.messages) == [COMPACTED]
    *_, note, _prompt = [text for _, *texts in conversation(server) for text in texts]
    assert "3. [ ] Ask" in note
    assert "Write" not in note
    assert "not wanted" not in note
    assert "Finished, with what came of it:" in note
    assert "1. [x] Read" in note


async def test_add_after_a_dropped_item(server: FakeServer) -> None:
    tools(
        server,
        todo(("Read", "done"), ("Fix", "pending"), ("Ask", "pending")),
        update({"id": 3, "status": "dropped"}),
        add({"text": "Retry", "after": 3}),
    )
    says(server, "Ok")
    async with await started() as session:
        await session.prompt("Go")
        (result,) = [m for m in results(session) if m["toolName"] == "todo"][-1:]
        await session.prompt("/todos")
    assert result["details"]["todos"] == [
        {"text": "Read", "status": "done"},
        {"text": "Fix", "status": "pending"},
        {"text": "Ask", "status": "dropped"},
        {"text": "Retry", "status": "pending", "after": 3},
    ]


async def test_a_dropped_item_comes_back_with_another_status(
    server: FakeServer,
) -> None:
    tools(
        server,
        todo(("Read", "done"), ("Fix", "pending")),
        update({"id": 2, "status": "dropped"}),
        update({"id": 2, "status": "in_progress"}),
    )
    says(server, "Ok")
    async with await started() as session:
        await session.prompt("Go")
        *_, last = [m for m in results(session) if m["toolName"] == "todo"]
    assert last["details"]["todos"][1] == {"text": "Fix", "status": "in_progress"}
    # And the note was not kept: the item was dropped, so the note was taken away.
    assert "note" not in last["details"]["todos"][1]


async def test_todos_allows_a_dropped_item(server: FakeServer) -> None:
    tools(
        server,
        todo(("Read", "done"), ("Fix", "dropped")),
    )
    says(server, "Ok")
    async with await started() as session:
        await session.prompt("Go")
        await session.prompt("/todos")
    (result,) = [m for m in results(session) if m["toolName"] == "todo"][-1:]
    assert result["details"]["todos"][1] == {"text": "Fix", "status": "dropped"}


async def test_an_older_ppi_shows_no_list_for_a_dropped_item(
    server: FakeServer, tmp_path: Path
) -> None:
    """The accepted cost: 0.4.1 has four statuses, so a dropped one is no list there."""
    tools(server, todo(("Read", "done"), ("Fix", "dropped")))
    says(server, "Ok")
    async with await started() as session:
        await session.prompt("Go")
        path = session.session_file
    assert path
    lines = path.read_text("utf-8").splitlines()
    assert any('"dropped"' in line for line in lines)
    old = [line.replace('"dropped"', '"later"') for line in lines]
    copy = path.with_name("old.jsonl")
    copy.write_text("\n".join(old) + "\n", "utf-8")
    user = User()
    says(server, "Ok")
    async with await started(session_file=copy, ui=user) as session:
        await session.prompt("Go")
        await session.prompt("/todos")
    assert user.seen[-1] == ("info", "The todo list is empty.")
