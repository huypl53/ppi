"""Drafts put aside with Ctrl-S, brought back with Ctrl-S or `/stash`.

The scenario of issue #72: type two drafts, stash both, ask something short, choose one
from the list, stash while the model works, and have the newest back after `/new`.
"""

import re
import time
from pathlib import Path

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply, anthropic_tools
from test_change_session import go_new
from test_cli import run
from test_interactive import (
    CTRL_C,
    STOP,
    UP,
    Window,
    asked,
    messages,
    opened,
)

CTRL_S, CTRL_J = "\x13", "\n"
LEFT = "\x1b[D"
CLEAR = "\x15"
# A word of several lines, for a draft that wraps in the window.
LONG = " ".join(f"word{number}" for number in range(30))


def status(window: Window) -> str:
    return window.text.rpartition("\n")[2]


def leave(window: Window) -> int:
    time.sleep(1.1)
    window.type(CTRL_C + CTRL_C)
    return window.leave()


def test_two_drafts_are_stashed_and_one_is_chosen(
    server: FakeServer, tmp_path: Path
) -> None:
    server.reply(*anthropic_reply("Short answer"))
    with opened() as window:
        window.send(f"draft one{CTRL_S}")
        shown = window.wait("1 stashed")
        assert re.search(r"^>\s*$", shown, re.MULTILINE)
        window.send(f"draft two{CTRL_S}")
        shown = window.wait("2 stashed")
        assert "> draft" not in shown
        # Nothing comes back by itself after a prompt is sent.
        window.send("quick question")
        shown = window.wait("Short answer")
        shown = window.wait_until_idle()
        assert "> draft" not in shown
        assert "2 stashed" in shown
        window.send("/stash")
        shown = window.wait("Enter to answer").rpartition(
            "Which message that was put aside?"
        )[2]
        assert re.search(r"^ +1  draft two", shown, re.MULTILINE)
        assert re.search(r"^ +2  draft one", shown, re.MULTILINE)
        window.send("2")
        shown = window.wait("> draft one")
        assert "> Number" not in shown and "> 2" not in shown
        window.wait_until_idle()
        assert "1 stashed" in status(window)
        assert "> draft one" in window.text
        # Not sent: it waits in the editor until Enter.
        assert server.requests[0].body["messages"][-1]["content"][0]["text"] == (
            "quick question"
        )
        assert leave(window) == 0
    assert asked(server) == ["quick question"]
    users = [m["content"][0]["text"] for m in messages(tmp_path) if m["role"] == "user"]
    assert users == ["quick question"]


def test_ctrl_s_brings_the_last_one_back_and_twice_gives_the_draft_back(
    server: FakeServer,
) -> None:
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.type("a long" + CTRL_J + "draft" + CTRL_S)
        window.wait("1 stashed")
        # Pressing it twice gives the draft back as it was.
        window.type(CTRL_S)
        window.wait(lambda text: "> a long" in text)
        shown = window.wait_until_idle()
        assert "stashed" not in status(window)
        assert "a long\ndraft" in shown
        # Put aside again, then something else is sent: the draft does not come back
        # by itself after a prompt, and waits with the others.
        window.type(CTRL_S)
        window.wait("1 stashed")
        window.send("to send")
        window.wait("Fine")
        shown = window.wait_until_idle()
        assert "a long" not in shown.rpartition("Fine")[2]
        assert "1 stashed" in status(window)
        # In an empty editor, Ctrl-S brings it back.
        window.type(CTRL_S)
        window.wait("> a long")
        shown = window.wait_until_idle()
        assert "stashed" not in status(window)
        assert leave(window) == 0
    assert asked(server) == ["to send"]


def test_draft_comes_back_with_its_cursor(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        # Three lines, and the cursor on the second one, in the middle of a word.
        window.type("first line" + CTRL_J + "second line" + CTRL_J + "third line")
        window.wait("> first line")
        window.type(UP + LEFT * 2)
        window.type(CTRL_S)
        window.wait("1 stashed")
        window.type("x")
        window.wait("> x")
        # Put that aside too, so that the one with the cursor is not the newest.
        window.type(CTRL_S)
        window.wait("2 stashed")
        # The newest comes back, then the one with the cursor.
        window.type(CTRL_S)
        window.wait("> x")
        window.type(CLEAR + CTRL_S)
        shown = window.wait(lambda text: "> first line" in text)
        shown = window.wait_until_idle()
        assert "first line\nsecond line\nthird line" in shown
        # The cursor is where it was: before "ne" of the second line. Typing shows it.
        window.type("X")
        window.wait(lambda text: "lXine" in text)
        assert "first line\nsecond lXine\nthird line" in window.text
        assert "stashed" not in status(window)
        assert leave(window) == 0
    assert server.requests == []


def test_ctrl_s_while_the_model_works(server: FakeServer, tmp_path: Path) -> None:
    wait = "until [ -e go ] || [ $SECONDS -gt 60 ]; do sleep 0.01; done"
    server.reply(*anthropic_tools(("bash", {"command": wait})))
    server.reply(*anthropic_reply("Done"))
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.send("Go")
        window.wait("… bash")
        window.type("while you wait" + CTRL_S)
        shown = window.wait("1 stashed")
        assert "Working" in status(window)
        assert "> while" not in shown
        Path("go").touch()
        window.wait("Done")
        shown = window.wait_until_idle()
        assert "> while" not in shown
        assert "1 stashed" in status(window)
        # Given back right after a `bash` call has run: no freeze (XOFF).
        window.type(CTRL_S)
        window.wait("> while you wait")
        window.wait_until_idle()
        assert "stashed" not in status(window)
        assert leave(window) == 0
    assert "while you wait" not in str([request.body for request in server.requests])


def test_stash_survives_a_new_session(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.type("for later" + CTRL_S)
        window.wait("1 stashed")
        go_new(window)
        assert "1 stashed" in status(window)
        window.type(CTRL_S)
        window.wait("> for later")
        window.wait_until_idle()
        assert "stashed" not in status(window)
        assert leave(window) == 0
    assert server.requests == []


def test_ctrl_s_with_nothing_to_stash_and_no_stash_changes_nothing(
    server: FakeServer,
) -> None:
    with opened() as window:
        before = window.text
        window.type(CTRL_S)
        time.sleep(0.5)
        assert window.text == before
        assert "stashed" not in status(window)
        assert leave(window) == 0
    assert server.requests == []


def test_stash_is_empty_names_the_key(server: FakeServer) -> None:
    with opened() as window:
        window.send("/stash")
        shown = window.wait("No message is put aside. Ctrl-S")
        shown = window.wait_until_idle()
        assert "Enter to answer" not in shown
        assert leave(window) == 0
    assert server.requests == []


ASKS_LATER = """
import asyncio
from pathlib import Path


def extension(pi):
    @pi.on("session_start")
    async def start(event, ctx):
        async def ask():
            while not Path("go").exists():
                await asyncio.sleep(0.01)
            await ctx.ui.confirm("Sure?")
        asyncio.create_task(ask())
"""


def test_ctrl_s_with_a_question_open_stashes_nothing(server: FakeServer) -> None:
    Path("asks.py").write_text(ASKS_LATER, encoding="utf-8")
    with opened("-e", "asks.py") as window:
        window.type("my draft")
        window.wait("> my draft")
        Path("go").touch()
        window.wait("Enter to answer")
        window.type(CTRL_S)
        time.sleep(0.5)
        # Nothing is stashed while the question is open.
        assert "Enter to answer" in window.text
        assert "stashed" not in status(window)
        # The draft stays.
        window.type(CTRL_C)
        window.wait("(no answer)")
        shown = window.wait_until_idle()
        assert "> my draft" in shown
        assert "stashed" not in status(window)
        # Ctrl-S then stashes it as usual.
        window.type(CTRL_S)
        window.wait("1 stashed")
        assert leave(window) == 0
    assert server.requests == []


def test_ctrl_c_clears_a_draft_and_up_brings_it_back(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.type("never mind")
        window.wait("> never mind")
        # Longer than for a double press, so that ppi stays.
        time.sleep(0.6)
        window.type(CTRL_C)
        shown = window.wait(lambda text: "never mind" not in text)
        assert "stashed" not in status(window)
        time.sleep(STOP)
        window.type("fine" + UP)
        shown = window.wait(lambda text: text.count("> never mind") == 1)
        assert "> never mind" in shown
        window.send("")
        window.wait("Fine")
        shown = window.wait_until_idle()
        assert "never mind" not in shown.rpartition("Fine")[2]
        assert leave(window) == 0
    assert asked(server) == ["never mind"]


def test_ctrl_c_with_an_empty_draft_adds_nothing(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.type("first")
        window.wait("> first")
        time.sleep(0.6)
        window.type(CTRL_C)
        window.wait(lambda text: "first" not in text)
        time.sleep(STOP)
        # An empty draft: Ctrl-C adds nothing, and leaves nothing to recall.
        window.type(CTRL_C)
        time.sleep(0.6)
        window.type("later" + UP)
        shown = window.wait(lambda text: text.count("> first") == 1)
        assert "> later" not in shown
        window.send("")
        window.wait("Fine")
        assert leave(window) == 0
    assert asked(server) == ["first"]


def test_a_draft_that_is_given_back_opens_no_menu(server: FakeServer) -> None:
    with opened() as window:
        window.type("/model anthropic/claude-sonnet-5-6")
        window.wait("> /model anthropic")
        time.sleep(0.6)
        window.type(CTRL_C)
        window.wait(lambda text: "/model" not in text)
        time.sleep(STOP)
        window.type(UP)
        shown = window.wait(lambda text: text.count("> /model anthropic") == 1)
        assert "claude-haiku" not in shown.rpartition("> /model anthropic")[2]
        # Enter sends it, as any other draft. Here that changes the model.
        window.send("")
        window.wait("\nModel: anthropic/claude-sonnet-5-6")
        window.wait_until_idle()
        window.type(CLEAR + "/quit\r")
        assert window.leave() == 0
    assert server.requests == []


def test_ctrl_c_twice_still_leaves_after_stashing(server: FakeServer) -> None:
    with opened() as window:
        window.type("gone" + CTRL_S)
        window.wait("1 stashed")
        window.type("and gone again" + CTRL_S)
        window.wait("2 stashed")
        window.type(CTRL_C + CTRL_C)
        assert window.leave() == 0
        assert window.is_as_before()
    assert server.requests == []


def test_stash_is_not_in_the_session(server: FakeServer, tmp_path: Path) -> None:
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.type("secret draft" + CTRL_S)
        window.wait("1 stashed")
        window.send("Hello")
        window.wait("Fine")
        window.wait_until_idle()
        assert leave(window) == 0
    assert asked(server) == ["Hello"]
    (path,) = (tmp_path / "home").rglob("*.jsonl")
    assert "secret draft" not in path.read_text("utf-8")


def test_stash_survives_resume(server: FakeServer, tmp_path: Path) -> None:
    server.reply(*anthropic_reply("Earlier answer"))
    assert run("-p", "Earlier").returncode == 0
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.type("kept" + CTRL_S)
        window.wait("1 stashed")
        window.send("/resume")
        shown = window.wait("Enter to answer").rpartition("Which session?")[2]
        (number,) = re.findall(r"^ +(\d+)  .*Earlier$", shown, re.MULTILINE)
        window.send(number)
        window.wait("\nResumed a session.\n")
        shown = window.wait_until_idle()
        assert "1 stashed" in status(window)
        window.type(CTRL_S)
        window.wait("> kept")
        assert leave(window) == 0
    assert asked(server) == ["Earlier"]
    assert len(list((tmp_path / "home").rglob("*.jsonl"))) == 1


def test_ctrl_s_does_not_freeze_the_terminal(server: FakeServer) -> None:
    """Ctrl-S is XOFF in a terminal that is not in raw mode. Output and keys must go on
    after it, also right after a `bash` call has run."""
    held = Barrier()
    server.reply(*anthropic_tools(("bash", {"command": "echo ran"})))
    server.reply(*anthropic_reply("Hel", held, "lo"))
    with opened() as window:
        window.send("Go")
        window.wait("✓ bash echo ran")
        window.wait("Hel")
        assert "Working" in status(window)
        window.type("after bash" + CTRL_S)
        shown = window.wait("1 stashed")
        assert "Working" in status(window)
        assert "> after" not in shown
        # The answer goes on coming, so Ctrl-S was not taken as XOFF.
        held.release()
        window.wait("lo\n")
        window.wait_until_idle()
        # And keys still work: the draft comes back.
        window.type(CTRL_S)
        window.wait("> after bash")
        shown = window.wait_until_idle()
        assert "stashed" not in status(window)
        assert "Hello" in shown
        assert leave(window) == 0
    assert len(server.requests) == 2
    assert "after bash" not in str([request.body for request in server.requests])


def test_draft_with_several_lines_is_shown_in_one_line_in_the_list(
    server: FakeServer,
) -> None:
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.type("one" + CTRL_J + "two" + CTRL_J + "three" + CTRL_S)
        window.wait("1 stashed")
        window.type(CLEAR + "second" + CTRL_S)
        window.wait("2 stashed")
        window.send("/stash")
        shown = window.wait("Enter to answer").rpartition(
            "Which message that was put aside?"
        )[2]
        assert re.search(r"^ +1  second$", shown, re.MULTILINE)
        assert re.search(r"^ +2  one two three$", shown, re.MULTILINE)
        window.send("2")
        window.wait("> one two three")
        shown = window.wait_until_idle()
        assert "one two three" in shown
        assert "1 stashed" in status(window)
        assert leave(window) == 0
    assert server.requests == []


def test_help_names_the_key_and_the_command(server: FakeServer) -> None:
    with opened() as window:
        window.send("/help")
        shown = window.wait("Ctrl-S")
        assert re.search(r"^/stash +", shown, re.MULTILINE)
        assert re.search(r"^Ctrl-S +", shown, re.MULTILINE)
        assert "/quit" in shown
        assert leave(window) == 0
    assert server.requests == []


def test_very_long_draft_is_stashed_and_cut_in_the_list(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Fine"))
    with opened(columns=60) as window:
        window.type(LONG + CTRL_S)
        window.wait("1 stashed")
        window.send("/stash")
        shown = window.wait("Enter to answer").rpartition(
            "Which message that was put aside?"
        )[2]
        found = re.search(r"^ +1  (.*)$", shown, re.MULTILINE)
        assert found is not None
        line = found[1]
        assert line.startswith("word0 word1")
        assert len(line) < 80
        assert "word29" not in line
        window.type(CTRL_C)
        window.wait("(no answer)")
        assert leave(window) == 0
    assert server.requests == []


def test_a_draft_that_ctrl_s_gives_back_opens_no_menu(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        # A command with an argument, which a menu would otherwise complete.
        window.type("/model anthropic/claude-sonnet-5-6" + CTRL_S)
        window.wait("1 stashed")
        window.type(CTRL_S)
        shown = window.wait("> /model anthropic")
        window.wait_until_idle()
        assert "claude-haiku" not in shown.rpartition("> /model anthropic")[2]
        assert "stashed" not in status(window)
        # Enter sends it, as any other draft. Here that changes the model.
        window.send("")
        window.wait("\nModel: anthropic/claude-sonnet-5-6")
        window.wait_until_idle()
        window.type(CLEAR + "/quit\r")
        assert window.leave() == 0
    assert server.requests == []


def test_two_drafts_that_look_alike_in_the_list(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.type("same beginning" + CTRL_S)
        window.wait("1 stashed")
        window.type("same beginning, but longer" + CTRL_S)
        window.wait("2 stashed")
        window.send("/stash")
        window.wait("Enter to answer")
        window.send("1")
        # The newest, whichever of the two lines that look alike was meant.
        window.wait("> same beginning, but longer")
        window.wait_until_idle()
        assert "1 stashed" in status(window)
        assert leave(window) == 0
    assert server.requests == []


@pytest.mark.parametrize("ends", [("AAA", "BBB"), ("A" * 200 + "x" * 30, "x" * 30)])
def test_each_of_two_long_drafts_that_begin_alike_can_be_chosen(
    server: FakeServer, ends: tuple[str, str]
) -> None:
    """In the second case even their lines in the list are the same."""
    begin = "Review this file and say what is wrong with it, in the usual form: " * 2
    with opened() as window:
        for count, end in enumerate(ends, 1):
            window.type(begin + end + CTRL_S)
            window.wait(f"{count} stashed")
        window.send("/stash")
        window.wait("Enter to answer")
        window.send("2")
        window.wait("· 1 stashed")
        assert "AAA" in window.wait_until_idle().rpartition("> Review")[2]
        assert leave(window) == 0
    assert server.requests == []
