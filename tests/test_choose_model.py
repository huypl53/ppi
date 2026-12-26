"""Choosing a model in a conversation: the menu after `/model `, and the list."""

import json
import re
from pathlib import Path

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply
from test_dialogs import ASKS
from test_interactive import CTRL_C, Window, opened
from test_sessions import read

from ppi import ModelNotFoundError, create_agent_session

DOWN = "\x1b[B"
OPUS = "anthropic/claude-opus-5-6"
SONNET = "anthropic/claude-sonnet-5-6"
HAIKU = "anthropic/claude-haiku-5-5"


def configure(home: Path, models: list[dict[str, object]]) -> None:
    path = home / ".ppi" / "settings.json"
    path.parent.mkdir(exist_ok=True)
    provider = {"baseUrl": "http://localhost:9/v1", "models": models}
    path.write_text(json.dumps({"providers": {"acme": provider}}), encoding="utf-8")


def changes(home: Path) -> list[str]:
    (path,) = home.rglob("*.jsonl")
    return [
        f"{entry['provider']}/{entry['modelId']}"
        for entry in read(path)
        if entry["type"] == "model_change"
    ]


def menu(window: Window) -> list[str]:
    """What is between the message and the status line."""
    lines = window.text.rpartition("\n> ")[2].split("\n")[1:-1]
    return [line.strip() for line in lines if line.strip()]


def test_menu_finds_a_model_by_parts_of_its_name(
    server: FakeServer, tmp_path: Path
) -> None:
    server.reply(*anthropic_reply("Fine"))
    server.reply(*anthropic_reply("Good"))
    with opened() as window:
        window.type("/model ")
        window.wait("anthropic/claude-fable-5-2")
        window.type("5-6")
        window.wait(lambda _: len(menu(window)) == 2)
        opus, sonnet = menu(window)
        assert re.search(rf"{OPUS} +current · 1,000,000 tokens · \$4 in, \$20", opus)
        assert re.search(rf"{SONNET} +1,000,000 tokens · \$2 in, \$10 out", sonnet)
        window.type(CTRL_C + "/model SON anth")
        window.wait(lambda _: len(menu(window)) == 2 and "sonnet" in menu(window)[1])
        window.type("\t")
        window.wait(f"> /model {SONNET}")
        window.type(DOWN)
        window.wait("> /model anthropic/claude-sonnet-5-5")
        window.type("\r")
        window.wait("\nModel: anthropic/claude-sonnet-5-5\n")
        window.send("Hi")
        window.wait("Fine")
        window.wait_until_idle()
        # All at once, so that Tab comes before the menu.
        window.type("/model haiku\t\r")
        window.wait(f"\nModel: {HAIKU}\n")
        window.send("More")
        window.wait("Good")
    used = [request.body["model"] for request in server.requests]
    assert used == ["claude-sonnet-5-5", "claude-haiku-5-5"]
    assert changes(tmp_path / "home")[1:] == ["anthropic/claude-sonnet-5-5", HAIKU]


def test_models_without_a_key_come_last_and_say_so(server: FakeServer) -> None:
    with opened() as window:
        window.send("/model")
        shown = window.wait("Number from 1 to")
        lines = re.findall(r"^ +\d+  (\S+)(.*)$", shown, re.MULTILINE)
        without = [name for name, facts in lines if "no API key" in facts]
        assert without
        assert all(name.startswith("openai/") for name in without)
        # The present one is where it can be seen, however long the list is.
        assert [name for name, _ in lines][-len(without) - 1 :] == [*without, OPUS]
        assert "current" in lines[-1][1]


def test_list_asks_for_a_model(server: FakeServer, tmp_path: Path) -> None:
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.send("/model")
        window.wait("Enter to answer")
        window.send("99")
        window.wait("No answer yet")
        window.type(CTRL_C)
        shown = window.wait("(no answer)")
        assert "Model:" not in shown
        window.wait_until_idle()
        window.send("/model")
        shown = window.wait("Enter to answer")
        (number,) = set(re.findall(rf"^ +(\d+)  {HAIKU}", shown, re.MULTILINE))
        window.send(number)
        window.wait(f"\nModel: {HAIKU}\n")
        window.wait_until_idle()
        window.send("Hi")
        window.wait("Fine")
    assert changes(tmp_path / "home") == [OPUS, HAIKU]


def test_many_models_in_a_small_window(server: FakeServer, tmp_path: Path) -> None:
    configure(tmp_path / "home", [{"id": f"model-{n:03}"} for n in range(200)])
    with opened() as window:
        window.resize(40, 10)
        window.type("/model ")
        window.wait("> /model\n anthropic/")
        window.type("acm 17")
        window.wait(lambda text: "acme/model-017" in text and "fable" not in text)
        window.type("8")
        window.wait(lambda _: menu(window) == ["acme/model-178"])
        window.type(CTRL_C)
        window.wait("\n>\n")
        window.send("/model")
        shown = window.wait("Enter to answer")
        assert re.search(rf"211  {OPUS}", shown)
        assert "Number from 1 to 211:" in shown
        window.send("50")
        window.wait("Model: acme/model-")


def test_unknown_name_gets_the_nearest(server: FakeServer) -> None:
    with opened() as window:
        window.send("/model claude-haiku-9")
        shown = window.wait("Did you mean")
        assert f"Did you mean {HAIKU}?" in shown
        assert "\nModel:" not in shown
        window.wait(f"\n{OPUS}")


def test_question_of_an_extension_waits_for_the_choice(server: FakeServer) -> None:
    Path("asks.py").write_text(ASKS, encoding="utf-8")
    barrier = Barrier()
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    server.reply(*anthropic_reply("Fine"))
    with opened("-e", "asks.py") as window:
        window.send("Go")
        window.wait("Hel")
        window.send("/one now")
        window.send("/model")
        window.wait("Enter to answer")
        window.type("1")
        Path("now").touch()
        with pytest.raises(AssertionError):
            window.wait("One", 1.5)
        window.type("\r")
        window.wait("Model: anthropic/claude-fable-5-2")
        window.wait("\nOne\n")
        window.wait("Enter to answer")
        window.send("Bob")
        window.wait("got 'Bob'")
        barrier.release()
        window.wait_until_idle()
        window.send("More")
        window.wait("Fine")
    used = [request.body["model"] for request in server.requests]
    assert used == ["claude-opus-5-6", "claude-fable-5-2"]


def test_models_of_the_settings_after_a_reload(
    server: FakeServer, tmp_path: Path
) -> None:
    home = tmp_path / "home"
    configure(home, [{"id": "old"}])
    with opened() as window:
        window.type("/model acm")
        window.wait("acme/old")
        window.type(CTRL_C)
        # Odd names are allowed.
        configure(home, [{"id": "new one"}])
        window.send("/reload")
        window.wait("Loaded the settings again")
        window.wait_until_idle()
        window.type("/model acm")
        window.wait("acme/new one")
        assert "acme/old" not in "\n".join(menu(window))
        window.type("\t\r")
        window.wait("\nModel: acme/new one, thinking level: off\n")
        # One that is in no list works as well, and is then in ours.
        window.send("/model acme/unlisted")
        window.wait("\nModel: acme/unlisted\n")
        window.send("/model")
        window.wait("  acme/unlisted  current\n")


async def test_session_lists_its_models(server: FakeServer) -> None:
    async with await create_agent_session(
        settings={
            "providers": {
                "acme": {"baseUrl": "http://localhost:9/v1", "models": [{"id": "x"}]}
            }
        },
        persist=False,
    ) as session:
        names = [f"{model.provider}/{model.id}" for model in session.known_models]
        assert OPUS in names
        assert "acme/x" in names
        for wrong, near in (
            ("claude-haiku-9", HAIKU),
            ("Haiku", HAIKU),
            ("gpt6-luna", "openai/gpt-6-luna"),
            ("anthropc/claude-opus-5-6", OPUS),
        ):
            with pytest.raises(ModelNotFoundError, match=f"Did you mean {near}"):
                session.set_model(wrong)
        for wrong in ("nobody/knows", ""):
            with pytest.raises(ModelNotFoundError) as caught:
                session.set_model(wrong)
            assert "Did you mean" not in str(caught.value)


PROVIDES = """
def extension(pi):
    pi.register_provider("openai", {"models": []})
    pi.register_provider("anthropic", {"models": [{"id": "claude-opus-5-6"}]})
"""


def test_models_of_an_extension_after_a_reload(server: FakeServer) -> None:
    path = Path("provides.py")
    path.write_text(PROVIDES, encoding="utf-8")
    with opened("-e", path) as window:
        window.type("/model ")
        window.wait(lambda _: len(menu(window)) == 1)
        window.type(CTRL_C)
        window.send("/model")
        window.wait("Number from 1 to 1:")
        window.wait("Enter to answer")
        window.send("1")
        window.wait(f"\nModel: {OPUS}\n")
        path.write_text(
            PROVIDES.replace('[{"id"', '[{"id": "added"}, {"id"'), encoding="utf-8"
        )
        window.send("/reload")
        window.wait("Loaded the settings again")
        window.wait_until_idle()
        window.type("/model ")
        window.wait(lambda _: menu(window)[:1] == ["anthropic/added"])
        # Ctrl-C would still belong to the reload.
        window.send("\x7f")
        window.wait("Number from 1 to 2:")


UP, BACKSPACE, LEFT = "\x1b[A", "\x7f", "\x1b[D"
CTRL_U, CTRL_W = "\x15", "\x17"


def test_menu_follows_what_is_deleted(server: FakeServer) -> None:
    with opened() as window:
        window.type("/comx")
        window.wait("> /comx")
        assert menu(window) == []
        window.type(BACKSPACE)
        window.wait(lambda _: "/compact" in "".join(menu(window)))
        window.type(CTRL_U)
        window.wait("\n>\n")
        window.wait(lambda _: "/compact" not in window.text)
        window.type("/model haikx")
        window.wait("> /model haikx")
        window.type(BACKSPACE)
        window.wait(lambda _: len(menu(window)) == 1 and HAIKU in menu(window)[0])
        window.type(" zzz")
        window.wait(lambda _: "zzz" in window.text and not menu(window))
        window.type(CTRL_W)
        window.wait(lambda _: len(menu(window)) == 1 and HAIKU in menu(window)[0])
        # In the middle, all of the text counts, and all of it is replaced.
        window.type(BACKSPACE + "u" + LEFT * 2 + "x")
        window.wait("> /model haixku\n")
        window.wait(lambda _: not menu(window))
        window.type(BACKSPACE)
        window.wait(lambda _: len(menu(window)) == 1 and HAIKU in menu(window)[0])
        window.type(DOWN)
        window.wait(f"> /model {HAIKU}\n")
        window.type("\r")
        window.wait(f"\nModel: {HAIKU}\n")


def test_choosing_after_a_deletion_keeps_the_menu(server: FakeServer) -> None:
    with opened() as window:
        window.type("/model sonx" + BACKSPACE)
        window.wait(lambda _: len(menu(window)) == 2)
        for key, name in (("\t", "5-6"), (DOWN, "5-5"), (UP, "5-6"), ("\t", "5-5")):
            window.type(key)
            window.wait(f"> /model anthropic/claude-sonnet-{name}\n")
            assert len(menu(window)) == 2
        window.type("\r")
        window.wait("\nModel: anthropic/claude-sonnet-5-5\n")


def test_fetched_and_late_commands_open_no_menu(server: FakeServer) -> None:
    with opened() as window:
        window.send("/model claude-haiku-5-5")
        window.wait(f"Model: {HAIKU}")
        window.send("/model claude-opus-5-6")
        window.wait(f"Model: {OPUS}")
        # In one go, so that a menu could come after Enter or Up.
        window.type("/model haikx" + BACKSPACE + "\r")
        window.wait("'haik' is not known")
        assert window.wait("\n>\n").endswith(f"\n>\n{OPUS} · medium")
        # The menu for this text would come after Up.
        window.type("/model haikx" + BACKSPACE + UP)
        window.wait("> /model haik\n")
        assert menu(window) == []
        window.type(UP)
        window.wait("> /model claude-opus-5-6\n")
        assert menu(window) == []
        window.type(UP)
        window.wait("> /model claude-haiku-5-5\n")
        window.type(DOWN)
        window.wait("> /model claude-opus-5-6\n")
        assert menu(window) == []


def test_command_that_comes_back_opens_no_menu(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hel", Barrier()))
    with opened() as window:
        window.send("Go")
        window.wait("Hel")
        # A message about a path, so it is queued.
        window.send("/tmp/mod haiku")
        window.wait("Steering: /tmp/mod haiku")
        window.type("/model haik")
        window.wait(lambda _: len(menu(window)) >= 1)
        window.type(CTRL_C)
        window.wait("Interrupted.")
        shown = window.wait_until_idle()
        assert shown.rpartition("\n> ")[2].split("\n")[:-1] == [
            "/tmp/mod haiku",
            "",
            "/model haik",
        ]
