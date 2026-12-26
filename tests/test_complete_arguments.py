"""Commands of extensions complete what follows their name."""

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply
from test_choose_model import BACKSPACE, CTRL_U, DOWN, menu
from test_interactive import CTRL_C, CTRL_D, Window, asked, opened
from test_resume import answer, text, user, write

from ppi import ExtensionAPI, ExtensionError, create_agent_session

EXTENSION = """
import asyncio

BAD = {
    "number": 5, "numbers": [1, 2], "text": "dev", "items": [{"value": "dev"}],
    "described": {"dev": None},
}

def extension(pi):
    def add(name, completions):
        @pi.register_command(name, completions=completions)
        def run(args, ctx):
            ctx.ui.notify(f"{name} got {args!r}")

    def deploy(typed):
        found = {"dev": "For you", "staging": "For the team", "prod east": "For all"}
        return {name: found[name] for name in found if name.startswith(typed)}

    def fail(typed):
        raise ValueError(f"no idea about {typed!r}")

    async def slow(typed):
        await asyncio.sleep(0 if typed == "now" else 5)
        return [f"slow-{typed}"]

    async def stubborn(typed):
        while True:
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                pass

    async def many(typed):
        return [name for n in range(1000) if typed in (name := f"item-{n:03}")]

    add("deploy", deploy)
    add("fail", fail)
    add("slow", slow)
    add("stubborn", stubborn)
    add("many", many)
    add("odd", lambda typed: {"\\x1b[31mred\\x1b[2J": "\\x1b[2Jgone\\nnext", "two\\nlines": ""})
    add("bad", lambda typed: BAD.get(typed))
    add("plain", None)
"""


@pytest.fixture
def extension() -> Path:
    path = Path("complete.py")
    path.write_text(EXTENSION, encoding="utf-8")
    return path


def rows(window: Window) -> list[list[str]]:
    """The text and the description of each line of the menu."""
    return [[part.strip() for part in line.split("  ", 1)] for line in menu(window)]


def test_menu_offers_what_the_extension_returns(
    server: FakeServer, extension: Path
) -> None:
    with opened("-e", extension) as window:
        window.type("/deploy ")
        window.wait(
            lambda _: (
                rows(window)
                == [
                    ["dev", "For you"],
                    ["staging", "For the team"],
                    ["prod east", "For all"],
                ]
            )
        )
        window.type("p")
        window.wait(lambda _: rows(window) == [["prod east", "For all"]])
        window.type(BACKSPACE)
        window.wait(lambda _: len(rows(window)) == 3)
        window.type(DOWN * 2)
        window.wait("> /deploy staging\n")
        window.type("\r")
        window.wait("deploy got 'staging'")
        # All at once, so that Tab comes before the menu. It replaces all of it.
        window.type("/deploy prod e\t")
        window.wait("> /deploy prod east\n")
        window.type("\r")
        window.wait("deploy got 'prod east'")
        # What is typed is sent, and not what the menu offers.
        window.type("/deploy s")
        window.wait("For the team")
        window.type("\r")
        window.wait("deploy got 's'")
    assert server.requests == []


def test_tab_still_completes_a_path(server: FakeServer, extension: Path) -> None:
    Path("notes.md").touch()
    with opened("-e", extension) as window:
        for command in ("plain", "deploy"):
            window.type(f"/{command} not\t")
            window.wait(f"> /{command} notes.md\n")
            window.type(CTRL_U)
            window.wait("\n>\n")


def test_a_failure_is_reported_once(server: FakeServer, extension: Path) -> None:
    server.reply(*anthropic_reply("Fine"))
    with opened("-e", extension) as window:
        window.type("/fail ")
        window.wait("no idea about ''")
        for key in "abc":
            window.type(key)
        window.type("\r")
        window.wait("fail got 'abc'")
        for typed in ("number", "numbers", "items", "text", "described"):
            window.type(f"/bad {typed}")
            window.wait(f"> /bad {typed}\n")
            window.type(CTRL_U)
            window.wait("\n>\n")
        window.type("/deploy ")
        shown = window.wait("For the team")
        assert shown.count("no idea about") == 1
        assert shown.count("failed in completions of /fail") == 1
        assert shown.count("failed in completions of /bad") == 1
        window.type(CTRL_U + "Go\r")
        window.wait("Fine")
    assert asked(server) == ["Go"]


@pytest.mark.parametrize("command", ["slow", "stubborn"])
def test_a_slow_function_holds_nothing_up(
    server: FakeServer, extension: Path, command: str
) -> None:
    server.reply(*anthropic_reply("Hel", Barrier()))
    slowest = 0.0
    with opened("-e", extension) as window:
        typed = f"/{command} "
        window.type(typed)
        for key in "abcdef":
            window.type(key)
            typed += key
            begun = time.monotonic()
            window.wait(f"> {typed}\n")
            slowest = max(slowest, time.monotonic() - begun)
        window.type("\r")
        window.wait(f"{command} got 'abcdef'", 2)
        window.send("Go")
        window.wait("Hel", 2)
        window.type(f"/{command} x" + CTRL_C)
        window.wait("Interrupted.", 2)
        window.wait_until_idle()
        window.type(CTRL_U)
        if command == "slow":
            # Only the last one is shown.
            window.type("/slow now")
            window.wait("slow-now", 2)
            window.type(CTRL_U)
        window.wait("\n>\n")
        window.type(f"/{command} y" + CTRL_U + CTRL_D)
        begun = time.monotonic()
        assert window.leave() == 0
        # A function that does not let itself be cancelled gets two seconds.
        assert time.monotonic() - begun < 4
    # The limit is 0.1 s, and a busy machine needs some room.
    assert slowest < 0.3


def test_late_texts_are_dropped_once_more_is_typed(
    server: FakeServer, extension: Path
) -> None:
    code = extension.read_text(encoding="utf-8").replace("else 5", "else 0.5")
    extension.write_text(code, encoding="utf-8")
    with opened("-e", extension) as window:
        window.type("/slow a")
        window.wait("slow-a")
        window.type("b" + CTRL_U + "/deploy ")
        window.wait("For the team")
        with pytest.raises(AssertionError):
            window.wait("slow-ab", 1)


def test_many_and_odd_texts(server: FakeServer, extension: Path) -> None:
    with opened("-e", extension) as window:
        window.type("/many ")
        window.wait(lambda _: len(menu(window)) == 12)
        window.type("77")
        window.wait(lambda _: "item-077" in menu(window)[0])
        window.type("7\t")
        window.wait("> /many item-777\n")
        window.type(CTRL_U + "/odd ")
        window.wait(
            lambda _: rows(window) == [["red?[2J", "?[2Jgone next"], ["two lines"]]
        )
        assert "/help lists the commands" in window.text
        window.type("\t")
        window.wait("> /odd ^[[31mred^[[2J")
        window.type("\r")
        window.wait("odd got '\\x1b[31mred\\x1b[2J'")


def test_reload_uses_the_new_function(server: FakeServer, extension: Path) -> None:
    with opened("-e", extension) as window:
        window.type("/fail ")
        window.wait("no idea about ''")
        window.type(CTRL_U + "/deploy ")
        window.wait("For the team")
        code = extension.read_text(encoding="utf-8").replace("For the team", "New")
        extension.write_text(code, encoding="utf-8")
        window.type(CTRL_U + "/reload\r")
        window.wait("Loaded the settings again")
        window.wait_until_idle()
        window.type("/deploy ")
        window.wait(lambda _: ["staging", "New"] in rows(window))
        # The new one may fail for another reason.
        window.type(CTRL_U + "/fail ")
        window.wait(lambda shown: shown.count("no idea about ''") == 2)


def test_presets_are_offered(server: FakeServer, tmp_path: Path) -> None:
    path = tmp_path / "home" / ".ppi" / "settings.json"
    path.parent.mkdir(exist_ok=True)
    presets = {
        "fast": {"model": "anthropic/claude-haiku-5-5", "thinking": "low"},
        "strong": {"model": "anthropic/claude-opus-5-6", "thinking": "high"},
    }
    path.write_text(
        json.dumps({"extensions": ["builtin:presets"], "presets": presets}),
        encoding="utf-8",
    )
    fast = ["fast", "anthropic/claude-haiku-5-5, thinking low"]
    with opened() as window:
        window.type("/preset ")
        window.wait(
            lambda _: (
                rows(window)
                == [fast, ["strong", "anthropic/claude-opus-5-6, thinking high"]]
            )
        )
        window.type("f")
        window.wait(lambda _: rows(window) == [fast])
        window.type("\t\r")
        window.wait("Now using fast")


def test_trace_offers_the_latest_sessions(server: FakeServer, tmp_path: Path) -> None:
    folder = tmp_path / "home" / ".ppi" / "sessions" / "--elsewhere--"
    folder.mkdir(parents=True)
    for number in range(30):
        id_ = f"{number:02}ab"
        path = write(
            folder / f"2026_{id_}.jsonl",
            user(f"Prompt\n{number}"),
            answer(text("Fine")),
            user("Later"),
            id=id_,
        )
        os.utime(path, (number, number))
    (folder / "2026_damaged.jsonl").write_text("[1]\ndamaged", encoding="utf-8")
    os.mkfifo(folder / "2026_pipe.jsonl")
    with opened("-e", "builtin:trace") as window:
        window.type("/trace ")
        window.wait(lambda _: len(menu(window)) == 12)
        first, *_ = rows(window)
        assert first[0] == "29ab"
        assert first[1].endswith("Prompt 29")
        # Also one that is not among the latest.
        window.type("03")
        window.wait(lambda _: [row[0] for row in rows(window)] == ["03ab"])
        window.type("\t")
        window.wait("> /trace 03ab\n")


async def test_an_application_gets_the_texts() -> None:
    errors: list[ExtensionError] = []

    def one(pi: ExtensionAPI) -> None:
        pi.register_command("say", completions=lambda typed: [f"{typed}!"])(print)
        pi.register_command("plain")(print)
        pi.register_command("fail", completions=lambda typed: [][1])(print)

    def two(pi: ExtensionAPI) -> None:
        async def completions(typed: str) -> dict[str, str]:
            return {typed: "Two"}

        pi.register_command("say", completions=completions)(print)

    def three(pi: ExtensionAPI) -> None:
        wrong: Any = ["a"]
        pi.register_command("x", completions=wrong)(print)

    async with await create_agent_session(
        extensions=[one, two, three], on_extension_error=errors.append
    ) as session:
        assert await session.complete_command("say:1", "a b") == {"a b!": ""}
        assert await session.complete_command("say:2", "a") == {"a": "Two"}
        for name in ("plain", "unknown", "fail", "fail"):
            assert await session.complete_command(name, "") == {}
        wrong, failed = errors
        assert 'The completions of command "x" must be a function' in str(wrong)
        assert failed.event == "completions of /fail"
