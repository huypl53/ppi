"""`/thinking` sets the thinking level in a conversation, as `/model` sets the model."""

import json
import re
from pathlib import Path
from typing import Any

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply, openai_reply
from test_choose_model import HAIKU, menu
from test_cli import PPI, run
from test_interactive import CTRL_C, CTRL_D, opened, started
from test_sessions import read

from ppi import ExtensionAPI, create_agent_session

OPUS = "anthropic/claude-opus-5-6"
THINKS = ["low", "medium", "high", "xhigh", "max"]
"""The levels of a built-in model that always thinks, as in the catalog of pi 1.11.0."""


@pytest.fixture
def settings(server: FakeServer) -> dict[str, object]:
    """One provider, `acme`, with a model that cannot be asked to think."""
    return {
        "providers": {
            "acme": {
                "baseUrl": f"{server.url}/v1",
                "models": [{"id": "small", "reasoning": False}],
            }
        }
    }


def levels(home: Path) -> list[str]:
    (path,) = home.rglob("*.jsonl")
    return [
        entry["thinkingLevel"]
        for entry in read(path)
        if entry["type"] == "thinking_level_change"
    ]


def efforts(server: FakeServer) -> list[object]:
    return [request.body.get("output_config") for request in server.requests]


def configure(home: Path, server: FakeServer) -> None:
    """One provider, `acme`, with a model that cannot be asked to think."""
    path = home / ".ppi" / "settings.json"
    path.parent.mkdir(exist_ok=True)
    provider = {
        "baseUrl": f"{server.url}/v1",
        "models": [{"id": "small", "reasoning": False}],
    }
    path.write_text(json.dumps({"providers": {"acme": provider}}), encoding="utf-8")


def offered(window, names: list[str]) -> bool:
    """Whether the menu under the draft offers these levels, each on its own line."""
    shown = menu(window)
    return [line.split()[0] for line in shown] == names and all(
        line[len(name) :].strip() for line, name in zip(shown, names, strict=True)
    )


def talk(window, server: FakeServer, reply=None) -> None:
    """Send one message and wait for the answer that was scripted for it."""
    server.reply(*(reply or anthropic_reply("Fine")))
    window.send("Hi")
    window.wait("Fine")
    window.wait_until_idle()


def test_the_level_is_set_for_the_rest_of_the_session(
    server: FakeServer, tmp_path: Path
) -> None:
    server.reply(*anthropic_reply("Fine"))
    server.reply(*anthropic_reply("Good"))
    server.reply(*anthropic_reply("Well"))
    with opened() as window:
        window.type("/thinking ")
        window.wait(lambda _: offered(window, THINKS))
        # As in pi, what each level means is said, and Tab takes the first that fits.
        window.wait("Deep reasoning")
        window.type("hi\t\r")
        window.wait("\nThinking level: high\n")
        window.send("Hi")
        window.wait("Fine")
        window.wait_until_idle()
        window.wait(f"{OPUS} · high · context")
        # The same level again adds no entry.
        window.send("/thinking high")
        window.wait(lambda text: text.count("Thinking level: high") == 2)
        window.wait_until_idle()
        window.send("More")
        window.wait("Good")
        window.wait_until_idle()
        # As in pi, the case does not matter.
        window.send("/thinking LOW")
        window.wait("\nThinking level: low\n")
        window.send("Again")
        window.wait("Well")
        window.wait_until_idle()
        window.type(CTRL_D)
        assert window.leave() == 0
    assert efforts(server) == [
        {"effort": "high"},
        {"effort": "high"},
        {"effort": "low"},
    ]
    assert levels(tmp_path / "home") == ["medium", "high", "low"]


def test_alone_it_asks_and_an_answer_sets_the_level(
    server: FakeServer, tmp_path: Path
) -> None:
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.send("/thinking")
        shown = window.wait("Enter to answer")
        assert "How much should the model think?" in shown
        assert "Number from 1 to 5:" in shown
        # The present one is last, right above the question.
        assert re.search(
            r"^ +5  medium  Moderate reasoning · current$", shown, re.MULTILINE
        )
        assert re.search(r"^ +1  low  Light reasoning$", shown, re.MULTILINE)
        assert not re.search(r"^ +\d+ +(off|minimal)", shown, re.MULTILINE)
        window.send("2")
        window.wait("\nThinking level: high\n")
        window.wait_until_idle()
        window.send("Hi")
        window.wait("Fine")
        window.wait_until_idle()
    assert efforts(server) == [{"effort": "high"}]
    assert levels(tmp_path / "home") == ["medium", "high"]


def test_alone_it_asks_and_ctrl_c_changes_nothing(
    server: FakeServer, tmp_path: Path
) -> None:
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.send("/thinking")
        window.wait("Enter to answer")
        window.type(CTRL_C)
        shown = window.wait("(no answer)")
        assert "Thinking level:" not in shown
        window.wait_until_idle()
        window.send("Hi")
        window.wait("Fine")
        window.wait_until_idle()
    assert efforts(server) == [{"effort": "medium"}]
    assert levels(tmp_path / "home") == ["medium"]


def test_a_model_without_thinking_says_so_and_offers_only_off(
    server: FakeServer, tmp_path: Path
) -> None:
    configure(tmp_path / "home", server)
    with started(PPI, "--model", "acme/small") as window:
        window.wait(lambda _: b"/help lists the commands" in window.raw)
        window.wait("acme/small")
        window.send("/thinking")
        shown = window.wait("Enter to answer")
        assert "acme/small does not support thinking." in shown
        assert re.search(r"^ +1  off  No reasoning · current$", shown, re.MULTILINE)
        assert "Number from 1 to 1:" in shown
        window.type(CTRL_C)
        window.wait("(no answer)")
        window.wait_until_idle()
        window.type("/thinking ")
        window.wait(lambda _: offered(window, ["off"]))
        # Tab takes the only one there is.
        window.type("\t\r")
        window.wait("\nThinking level: off\n")
        window.send("/thinking high")
        window.wait("Thinking level: off. The model does not have the level high.")
        talk(window, server, openai_reply("Fine"))
        window.type(CTRL_D)
        assert window.leave() == 0
    # Nothing asks the server for a level: it decides itself how much to think.
    assert efforts(server) == [None]
    assert levels(tmp_path / "home") == ["off"]


def test_an_unknown_level_lists_them_and_changes_nothing(
    server: FakeServer, tmp_path: Path
) -> None:
    with opened() as window:
        window.send("/thinking hihg")
        shown = window.wait("Unknown thinking level")
        assert (
            'Unknown thinking level "hihg". Available levels: low, medium, high, '
            "xhigh, max." in shown
        )
        window.wait(f"\n{OPUS} · medium")
        talk(window, server)
        window.type(CTRL_D)
        assert window.leave() == 0
    assert efforts(server) == [{"effort": "medium"}]
    assert levels(tmp_path / "home") == ["medium"]


def test_a_level_the_model_lacks_becomes_the_next_higher_one(
    server: FakeServer, tmp_path: Path
) -> None:
    """Opus always thinks, so "off" is not one of its levels."""
    with opened() as window:
        window.send("/thinking off")
        window.wait("Thinking level: low. The model does not have the level off.")
        talk(window, server)
    assert levels(tmp_path / "home") == ["medium", "low"]


def test_during_an_answer_it_applies_from_the_next_request_on(
    server: FakeServer, tmp_path: Path
) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.send("Hi")
        window.wait("Hel")
        # The answer is still streaming.
        window.send("/thinking high")
        window.wait("\nThinking level: high\n")
        barrier.release()
        window.wait("Hello")
        window.wait_until_idle()
        window.send("More")
        window.wait("Fine")
        window.wait_until_idle()
        window.type(CTRL_D)
        assert window.leave() == 0
    assert efforts(server) == [{"effort": "medium"}, {"effort": "high"}]
    assert levels(tmp_path / "home") == ["medium", "high"]


def test_the_menu_offers_what_the_model_takes(server: FakeServer) -> None:
    """Haiku can answer without thinking, so it has "off". None has "minimal"."""
    with started(PPI, "--model", HAIKU) as window:
        window.wait(lambda _: b"/help lists the commands" in window.raw)
        window.type("/thinking ")
        window.wait(lambda _: offered(window, ["off", *THINKS]))


async def test_the_sdk_lists_the_levels_that_the_model_takes(
    server: FakeServer, settings: dict[str, object]
) -> None:
    """As in the catalog of pi 1.11.0, and what `/thinking` offers."""
    server.reply(*openai_reply("Fine"))
    levels = {}
    for model in ("anthropic/claude-opus-5-6", HAIKU, "acme/small", "acme/big"):
        async with await create_agent_session(
            settings=settings, model=model, persist=False
        ) as session:
            levels[model] = session.thinking_levels
            if model == "acme/small":
                assert session.thinking_level == "off"
                await session.prompt("Hi")
    assert levels == {
        OPUS: tuple(THINKS),
        HAIKU: ("off", *THINKS),
        "acme/small": ("off",),
        "acme/big": ("off", "minimal", *THINKS),
    }
    # Nothing asks a model without thinking for a level.
    [request] = server.requests
    assert "reasoning_effort" not in request.body


async def test_a_model_without_thinking_gets_off_whatever_is_asked(
    server: FakeServer, settings: dict[str, object]
) -> None:
    server.reply(*openai_reply("Fine"))
    async with await create_agent_session(
        settings=settings,
        model="acme/small",
        thinking_level="high",
        extensions=[asker()],
    ) as session:
        assert session.thinking_level == "off"
        await session.prompt("/high")
        await session.wait_for_idle()
        assert session.thinking_level == "off"
    [request] = server.requests
    assert "reasoning_effort" not in request.body


def asker() -> Any:
    def extension(pi: ExtensionAPI) -> None:
        @pi.register_command("high")
        def high(args: str, ctx: object) -> None:
            pi.set_thinking_level("high")
            pi.send_user_message("go")

    return extension


def test_the_command_line_says_that_the_model_gets_off(
    server: FakeServer, tmp_path: Path
) -> None:
    home = tmp_path / "home"
    settings = home / ".ppi" / "settings.json"
    settings.parent.mkdir(exist_ok=True)
    provider = {
        "baseUrl": f"{server.url}/v1",
        "models": [{"id": "small", "reasoning": False}],
    }
    settings.write_text(json.dumps({"providers": {"acme": provider}}), encoding="utf-8")
    server.reply(*openai_reply("Fine"))
    result = run(
        "-p", "--model", "acme/small", "--thinking", "high", "Hi", typed="Hi\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "Fine\n"
    assert (
        "Warning: acme/small does not have the thinking level high, so it gets off.\n"
        in result.stderr
    )
    [request] = server.requests
    assert "reasoning_effort" not in request.body


def test_reasoning_must_be_true_or_false(tmp_path: Path) -> None:
    home = tmp_path / "home"
    settings = home / ".ppi" / "settings.json"
    settings.parent.mkdir(exist_ok=True)
    provider = {
        "baseUrl": "http://localhost:9/v1",
        "models": [{"id": "m", "reasoning": "no"}],
    }
    settings.write_text(json.dumps({"providers": {"acme": provider}}), encoding="utf-8")
    result = run("-p", "Hi")
    assert result.returncode != 0
    assert "providers.acme.models m: reasoning must be true or false." in result.stderr
