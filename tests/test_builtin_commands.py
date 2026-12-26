"""The commands of the built-in extensions, which the terminal knows without importing
them: the list is the same as what each one registers when it is on."""

import re
from pathlib import Path

import pytest
from fake_server import FakeServer, anthropic_reply

from ppi import create_agent_session
from ppi._commands import LOOKS, OFF, unknown

SHIPPED = Path(__file__).parent.parent / "src" / "ppi" / "_builtin"
OUR_COMMANDS = ["/compact", "/help", "/model", "/quit", "/reload"]
WITHOUT_COMMAND = {"check", "fallback", "loop_guard"}


def shipped() -> list[str]:
    return sorted(
        path.stem for path in SHIPPED.iterdir() if not path.name.startswith(("_", "."))
    )


@pytest.mark.parametrize("name", shipped())
async def test_the_list_has_what_each_one_registers(
    server: FakeServer, name: str
) -> None:
    """Fails when an extension registers a command that is not in the list, and the
    other way round."""
    async with await create_agent_session(
        extensions=[f"builtin:{name}"], persist=False
    ) as session:
        found = {info.name: name for info in session.commands}
    kept = {command: owner for command, owner in OFF.items() if owner == name}
    assert found == kept


def test_the_list_names_only_those_that_ship() -> None:
    assert set(OFF.values()) == set(shipped()) - WITHOUT_COMMAND


def registered_in_files() -> dict[str, str]:
    """What the files register, read as text, so that a command cannot be added to a
    file without the list."""
    found: dict[str, str] = {}
    for name in shipped():
        folder = SHIPPED / name
        files = (
            [*folder.rglob("*.py")] if folder.is_dir() else [folder.with_suffix(".py")]
        )
        for path in files:
            for quoted, _flag in re.findall(
                r"register_command\(\s*(?:\"(\w+)\"|(FLAG)\b)",
                path.read_text("utf-8"),
            ):
                # `presets` registers its command under the name of its flag.
                found[quoted or "preset"] = name
    return found


def test_what_the_shipped_files_register() -> None:
    assert registered_in_files() == dict(OFF)


def test_what_looks_like_a_command() -> None:
    for text in (
        "/trace",
        "/modle x",
        "/jobs",
        "/skill:review",
        "/name:1",
        "/a-b_c",
        "/Preset",
    ):
        assert LOOKS.fullmatch(text.partition(" ")[0]), text
    for text in (
        "/tmp/x.py is broken",
        " /zzzz",
        "/",
        "/ hello",
        "/tmp/x.py",
        "///",
        "/a.b",
        "/tmp/",
        "/1abc",
    ):
        assert not LOOKS.fullmatch(text.partition(" ")[0]), text


def said(text: str, commands: list[str], enabled: list[str] | None = None) -> str:
    """What is said about the text, which must be something."""
    why = unknown(text, commands, enabled or [])
    assert why is not None, text
    return why


def test_what_is_said() -> None:
    commands = [*OUR_COMMANDS, "/skill:review", "/name:1"]
    assert said("/trace", commands) == (
        '/trace belongs to builtin:trace, which is off. Add "builtin:trace" to '
        '"extensions" in ~/.ppi/settings.json, then /reload. To send it anyway, start '
        "with a space."
    )
    assert said("/trace x", commands).startswith("/trace belongs to builtin:trace")
    assert "There is no command /modle." in said("/modle x", commands)
    assert "Did you mean /model? /help lists the commands." in said(
        "/modle x", commands
    )
    assert "Did you mean /jobs?" in said("/jobss", [*commands, "/jobs"])
    # A command of one that is off is close to nothing else.
    assert "Did you mean" not in said("/todos", commands)
    assert "Did you mean" not in said("/zzzz", commands)
    assert "/help lists the commands. To send it anyway, start with a space." in said(
        "/zzzz", commands
    )
    # Those that can run now are no mistake.
    assert unknown("/skill:review", commands) is None
    assert unknown("/name:1", commands) is None
    assert unknown("/help", commands) is None
    # And those of an extension that is on, or hidden by another one.
    assert unknown("/trace", commands, ["builtin:trace"]) is None
    assert unknown("/trace", ["/trace", *commands]) is None
    # A message is not touched.
    for text in (
        "/tmp/x.py is broken",
        " /zzzz",
        "/",
        "/ hello",
        "/tmp/x.py",
        "///",
        "/a.b",
        "hello /trace",
        "/1abc",
    ):
        assert unknown(text, commands) is None, text


def test_print_mode_does_not_change(server: FakeServer) -> None:
    """`ppi -p` sends such a text, as before."""
    from test_cli import run

    server.reply(*anthropic_reply("Fine"))
    result = run("-p", "/trace")
    assert (result.returncode, result.stdout) == (0, "Fine\n"), result.stderr
    assert server.requests[0].body["messages"][-1]["content"][-1]["text"] == "/trace"
