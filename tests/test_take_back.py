"""Up takes back what the user has queued, and the agent goes on."""

from pathlib import Path

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply, anthropic_tools
from test_interactive import UP, Window, asked, messages, opened

HINT = "\nUp to edit\n"
CTRL_U, DOWN = "\x15", "\x1b[B"
WAIT = "until [ -e go ] || [ $SECONDS -gt 60 ]; do sleep 0.01; done"


def queue_two(window: Window) -> None:
    window.send("one")
    window.wait("Steering: one\nUp to edit\n")
    window.type("two\x1b\r")
    window.wait("Steering: one\nFollow-up: two\nUp to edit\n")


def test_queued_messages_are_taken_back_and_sent_as_one(
    server: FakeServer, tmp_path: Path
) -> None:
    rest = Barrier()
    server.reply(*anthropic_reply("Hel", rest, "lo"))
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.send("Go")
        window.wait("Hel")
        queue_two(window)
        window.type("draft" + UP)
        shown = window.wait("> one\n\ntwo\n\ndraft\n")
        assert "Steering:" not in shown
        assert "Follow-up:" not in shown
        assert HINT not in shown
        assert "Working" in shown
        window.send(" changed")
        shown = window.wait("Steering: one  two  draft changed\nUp to edit\n")
        rest.release()
        window.wait("Fine")
        assert "Interrupted" not in window.wait_until_idle()
    found = messages(tmp_path)
    roles = [message["role"] for message in found]
    assert roles == ["user", "assistant", "user", "assistant"]
    assert found[1]["stopReason"] == "stop"
    assert found[1]["content"][0]["text"] == "Hello"
    assert asked(server) == ["Go", "one\n\ntwo\n\ndraft changed"]


def test_what_is_taken_back_and_cleared_is_not_sent(
    server: FakeServer, tmp_path: Path
) -> None:
    rest = Barrier()
    server.reply(*anthropic_reply("Hel", rest, "lo"))
    with opened() as window:
        window.send("Go")
        window.wait("Hel")
        queue_two(window)
        window.type(UP)
        window.wait("> one\n\ntwo\n")
        window.type(CTRL_U * 4)
        window.wait("\n>\n")
        rest.release()
        window.wait("Hello")
        window.wait_until_idle()
    assert [message["role"] for message in messages(tmp_path)] == ["user", "assistant"]
    assert asked(server) == ["Go"]


def test_up_below_the_first_line_only_moves_the_cursor(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hel", Barrier(), "lo"))
    with opened() as window:
        window.send("Go")
        window.wait("Hel")
        queue_two(window)
        window.type("first\nsecond" + UP + "!")
        assert "Follow-up: two\nUp to edit\n" in window.wait("> first!\nsecond\n")
        window.type(UP)
        window.wait("> one\n\ntwo\n\nfirst!\nsecond\n")


def test_up_with_nothing_queued_shows_the_last_prompt(server: FakeServer) -> None:
    rest = Barrier()
    server.reply(*anthropic_reply("Hel", rest, "lo"))
    with opened() as window:
        window.send("Go")
        assert HINT not in window.wait("Hel")
        window.type(UP)
        assert "Working" in window.wait("Hel\n\n> Go\n")
        rest.release()
        window.wait("Hello")
        window.wait_until_idle()
        window.type(DOWN)
        window.wait("Hello\n\n>\n")
        window.type(UP)
        window.wait("Hello\n\n> Go\n")


def test_message_that_was_sent_is_not_taken_back(server: FakeServer) -> None:
    rest = Barrier()
    server.reply(*anthropic_tools(("bash", {"command": WAIT})))
    server.reply(*anthropic_reply("Tur", rest, "ned"))
    server.reply(*anthropic_reply("Last"))
    with opened() as window:
        window.send("Go")
        window.wait("… bash")
        queue_two(window)
        Path("go").touch()
        assert "Steering:" not in window.wait("Tur")
        window.type(UP)
        assert "Follow-up:" not in window.wait("Tur\n\n> two\n")
        window.send(" more")
        window.wait("Steering: two more\n")
        rest.release()
        window.wait("Last")
        window.wait_until_idle()
    assert asked(server) == ["Go", "one", "two more"]


SENDS = """
def extension(pi):
    @pi.on("message_start")
    def start(event, ctx):
        if event["message"]["role"] == "assistant" and not getattr(pi, "sent", False):
            pi.sent = True
            pi.send_user_message("theirs", deliver_as="followUp")
"""


@pytest.mark.parametrize("has_own", [True, False])
def test_message_of_an_extension_stays_queued(
    server: FakeServer, has_own: bool
) -> None:
    Path("sends.py").write_text(SENDS, encoding="utf-8")
    rest = Barrier()
    server.reply(*anthropic_reply("Hel", rest, "lo"))
    server.reply(*anthropic_reply("Fine"))
    with opened("-e", "sends.py") as window:
        window.send("Go")
        window.wait("Hel")
        assert HINT not in window.wait("Follow-up from sends.py: theirs\n")
        if has_own:
            window.send("mine")
            window.wait("Follow-up from sends.py: theirs\nUp to edit\n")
        window.type(UP)
        shown = window.wait("> mine\n" if has_own else "\n> Go\nWorking")
        assert "Follow-up from sends.py: theirs\n" in shown
        assert HINT not in shown
        rest.release()
        window.wait("Fine")
        window.wait_until_idle()
    assert asked(server) == ["Go", "theirs"]


def test_up_moves_in_an_open_menu(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hel", Barrier(), "lo"))
    with opened() as window:
        window.send("Go")
        window.wait("Hel")
        queue_two(window)
        window.type("/")
        window.wait("Summarize the older part")
        window.type(UP)
        assert "Follow-up: two\nUp to edit\n" in window.wait("\n> /session")


ASKS = """
def extension(pi):
    @pi.on("tool_call")
    async def ask(event, ctx):
        await ctx.ui.select("Sure?", ["Yes", "No"])
"""


def test_up_during_a_question_takes_nothing_back(server: FakeServer) -> None:
    Path("asks.py").write_text(ASKS, encoding="utf-8")
    rest = Barrier()
    reply = anthropic_tools(("bash", {"command": "true"}))
    server.reply(reply[0], rest, *reply[1:])
    server.reply(*anthropic_reply("Fine"))
    server.reply(*anthropic_reply("Last"))
    with opened("-e", "asks.py") as window:
        window.send("Go")
        window.wait("Working")
        queue_two(window)
        rest.release()
        window.wait("not the answer yet")
        window.type(UP)
        window.wait("Enter to answer")
        window.type(UP)
        window.send("1")
        window.wait("Last")
        window.wait_until_idle()
    assert asked(server)[1:] == ["one", "two"]
