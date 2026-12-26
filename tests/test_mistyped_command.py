"""A mistyped command is not sent to the model, and the user is told why (#58)."""

import time
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, anthropic_reply, anthropic_tools
from test_builtin import put, settings
from test_interactive import CTRL_C, Window, opened
from test_sessions import read

from ppi.interactive import DOUBLE_PRESS_SECONDS as DOUBLE_PRESS
from ppi.interactive import STOP_SECONDS as STOP

ADVICE = (
    '/trace belongs to builtin:trace, which is off. Add "builtin:trace" to '
    '"extensions" in ~/.ppi/settings.json, then /reload.'
)
ALT_ENTER = "\x1b\r"
"""Alt-Enter, as a terminal sends it: Escape and then Enter."""
LOOKS = "/tmp/x.py is broken"


def files(tmp_path: Path) -> list[Path]:
    return list((tmp_path / "home").rglob("*.jsonl"))


def messages(tmp_path: Path) -> list[dict[str, Any]]:
    return [
        entry["message"]
        for path in files(tmp_path)
        for entry in read(path)
        if entry["type"] == "message"
    ][1:]


def asked(server: FakeServer) -> list[str]:
    """What the user said last in each request."""
    return [
        "".join(
            block.get("text", "") for block in request.body["messages"][-1]["content"]
        )
        for request in server.requests
    ]


def leaves(window: Window) -> int:
    window.send("/quit")
    return window.leave()


def flat(window: Window) -> str:
    """The screen as one text, without the lines that the window has wrapped."""
    return "".join(window.text.split())


def draft(window: Window) -> str:
    """What is in the editor: the line of the prompt, before that of the status."""
    return window.text.rpartition("\n")[0].rpartition("\n")[2].strip()


def test_a_command_of_an_extension_that_is_off_is_not_sent(server: FakeServer) -> None:
    with opened() as window:
        window.send("/trace")
        window.wait(lambda _: "".join(ADVICE.split()) in flat(window))
        # The text stays in the editor, to be corrected.
        assert draft(window) == "> /trace", window.text
        # What the text says to do. Ctrl-C clears the draft first, as the user does.
        put(settings(), {"extensions": ["builtin:trace"]})
        window.send(CTRL_C)
        window.wait_until_idle()
        window.send("/reload")
        window.wait("builtin:trace")
        window.wait_until_idle()
        server.reply(*anthropic_reply("Hi there"))
        window.send("Hi")
        window.wait("Hi there")
        window.wait_until_idle()
        window.send("/trace")
        window.wait("The session is at http://127.0.0.1:")
        window.wait_until_idle()
        assert leaves(window) == 0
    assert asked(server) == ["Hi"]


@pytest.mark.parametrize(
    ("typed", "named"),
    [
        ("/modle x", "/model"),
        ("/modle", "/model"),
        ("/agen", "/agents"),
        ("/jbs", "/jobs"),
        ("/quitt", "/quit"),
    ],
)
def test_one_that_is_close_to_a_command_names_it(
    server: FakeServer, tmp_path: Path, typed: str, named: str
) -> None:
    """A name that is nearly that of a command is named, also one that is off."""
    with opened() as window:
        window.send(typed)
        window.wait(f"There is no command {typed.partition(' ')[0]}.")
        said = flat(window)
        assert f"Didyoumean{named}?" in said, said
        assert "/helpliststhecommands." in said, said
        assert draft(window) == f"> {typed}", window.text
        window.send(CTRL_C)
        assert leaves(window) == 0
    assert asked(server) == []
    assert files(tmp_path) == []


@pytest.mark.parametrize("typed", ["/q now", "/hel now"])
def test_the_start_of_a_name_with_more_is_not_a_command(
    server: FakeServer, tmp_path: Path, typed: str
) -> None:
    """As in pi, `/q` alone is `/quit`, but `/q now` is no command."""
    with opened() as window:
        window.send(typed)
        window.wait(f"There is no command {typed.partition(' ')[0]}.")
        assert "/helpliststhecommands." in flat(window)
        assert draft(window) == f"> {typed}", window.text
        window.send(CTRL_C)
        assert leaves(window) == 0
    assert asked(server) == []
    assert files(tmp_path) == []


@pytest.mark.parametrize("typed", ["/zzzz", "/xyz"])
def test_one_that_is_no_command_points_to_help(
    server: FakeServer, tmp_path: Path, typed: str
) -> None:
    with opened() as window:
        window.send(typed)
        window.wait(f"There is no command {typed}.")
        said = flat(window)
        assert "/helpliststhecommands." in said, said
        assert "Didyoumean" not in said, said
        assert draft(window) == f"> {typed}", window.text
        window.send(CTRL_C)
        assert leaves(window) == 0
    assert asked(server) == []
    assert files(tmp_path) == []


@pytest.mark.parametrize(
    "typed",
    [
        LOOKS,
        " /zzzz",
        "/ hello",
        "/tmp/x.py",
        "///",
        "/a.b",
        "/tmp/",
        "hello /trace",
    ],
)
def test_what_only_looks_like_a_command_is_sent(server: FakeServer, typed: str) -> None:
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.send(typed)
        window.wait("Fine")
        window.wait_until_idle()
        assert leaves(window) == 0
    assert asked(server) == [typed.strip()]


def test_what_the_text_says_works(server: FakeServer) -> None:
    """A space in front sends it anyway, also one that was typed before."""
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.send("/trace")
        window.wait(lambda _: "".join(ADVICE.split()) in flat(window))
        # The start of the line, then a space.
        window.type("\x01")
        window.type(" ")
        window.wait(">  /trace")
        window.send("")
        window.wait("Fine")
        window.wait_until_idle()
        assert leaves(window) == 0
    assert asked(server) == ["/trace"], asked(server)


@pytest.mark.parametrize("key", ["\r", ALT_ENTER], ids=["enter", "alt-enter"])
def test_during_an_answer_it_is_not_queued_either(
    server: FakeServer, tmp_path: Path, key: str
) -> None:
    wait = "until [ -e go ] || [ $SECONDS -gt 60 ]; do sleep 0.01; done"
    server.reply(*anthropic_tools(("bash", {"command": wait})))
    server.reply(*anthropic_reply("Turned"))
    with opened() as window:
        window.send("Go")
        window.wait("… bash")
        window.type(f"/trace{key}")
        window.wait(lambda _: "".join(ADVICE.split()) in flat(window))
        shown = window.text
        assert "Steering: /trace" not in shown
        assert "Follow-up: /trace" not in shown
        assert draft(window) == "> /trace", window.text
        Path("go").touch()
        window.wait("Turned")
        window.wait_until_idle()
        # The draft is still there. As the user does: Ctrl-C clears it once the run
        # is over, and a second one at once would leave.
        time.sleep(STOP)
        window.send(CTRL_C)
        window.wait(lambda text: draft(window) == ">")
        time.sleep(DOUBLE_PRESS)
        assert leaves(window) == 0
    # No request has it, and nothing of it is in the session.
    assert "/trace" not in [
        m["content"][0].get("text", "")
        for r in server.requests
        for m in r.body["messages"]
    ]
    roles = [message["role"] for message in messages(tmp_path)]
    assert roles == ["user", "assistant", "toolResult", "assistant"]
    assert messages(tmp_path)[0]["content"][0]["text"] == "Go"


def test_commands_of_extensions_and_resources_work_as_before(
    server: FakeServer, tmp_path: Path
) -> None:
    home = Path.home() / ".ppi"
    for name, word in (("mine", "Hello"), ("yours", "Cheers")):
        put(
            home / "extensions" / name / "__init__.py",
            "def extension(pi):\n"
            "    @pi.register_command('greet')\n"
            "    def greet(arguments, ctx):\n"
            f"        ctx.ui.notify(f'{word} {{arguments}}'.strip())\n",
        )
    put(
        home / "skills" / "review" / "SKILL.md",
        "---\nname: review\ndescription: Look at a change\n---\nReview it well.\n",
    )
    put(
        home / "prompts" / "explain.md",
        "---\ndescription: Explain a thing\n---\nExplain $1 please.\n",
    )
    server.reply(*anthropic_reply("Fine"))
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        # Two extensions share the name: as in pi, there is no `/greet`, but
        # `/greet:1` and `/greet:2`.
        window.send("/greet:1 world")
        window.wait("Hello world")
        window.wait_until_idle()
        window.send("/greet:2 world")
        window.wait("Cheers world")
        window.wait_until_idle()
        window.send("/skill:review")
        window.wait("Fine")
        window.wait_until_idle()
        window.send("/explain this")
        window.wait("Fine")
        window.wait_until_idle()
        assert leaves(window) == 0
    (skill, template) = asked(server)
    assert skill.startswith('<skill name="review"') and "Review it well." in skill
    assert "Explain this please." in template
