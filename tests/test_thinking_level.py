"""An extension can read and set the thinking level, as it can set the model."""

import json
from pathlib import Path
from typing import Any

import pytest
from fake_server import anthropic_reply, openai_reply
from test_sessions import read_all

from ppi import ExtensionAPI, create_agent_session


@pytest.fixture
def settings(server: Any, monkeypatch: Any) -> dict[str, Any]:
    """One OpenAI-compatible provider, `local`, served by the fake server."""
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    path = Path.home() / ".ppi" / "settings.json"
    path.parent.mkdir()
    path.write_text(
        json.dumps({"providers": {"local": {"baseUrl": f"{server.url}/v1"}}}),
        encoding="utf-8",
    )
    return {"providers": {"local": {"baseUrl": f"{server.url}/v1"}}}


def levels(path: Path | None) -> list[str]:
    assert path
    return [
        entry["thinkingLevel"]
        for entry in read_all(path)
        if entry["type"] == "thinking_level_change"
    ]


def writer() -> Any:
    """An extension whose commands read and choose the level."""

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_command("high")
        def high(args: str, ctx: object) -> None:
            pi.set_thinking_level("high")
            pi.send_user_message("go")

        @pi.register_command("again")
        def again(args: str, ctx: object) -> None:
            pi.set_thinking_level("high")

        @pi.register_command("medium")
        def medium(args: str, ctx: object) -> None:
            pi.set_thinking_level("medium")
            pi.send_user_message("go")

        @pi.register_command("bad")
        def bad(args: str, ctx: object) -> None:
            level: str = "extreme"
            with pytest.raises(ValueError, match="off, minimal, low"):
                pi.set_thinking_level(level)  # ty: ignore[invalid-argument-type]
            pi.send_user_message("still here")

    return extension


async def test_the_command_sets_the_level_of_the_next_request(server: Any) -> None:
    for _ in range(3):
        server.reply(*anthropic_reply("One"))
    async with await create_agent_session(extensions=[writer()]) as session:
        await session.prompt("Go")
        path = session.session_file
        await session.prompt("/high")
        assert session.thinking_level == "high"
        await session.wait_for_idle()
        await session.prompt("Once more")
    efforts = [request.body.get("output_config") for request in server.requests]
    assert efforts == [{"effort": "medium"}, {"effort": "high"}, {"effort": "high"}]
    assert levels(path) == ["medium", "high"]


async def test_the_audit_names_the_extension_before_the_change(
    server: Any,
) -> None:
    server.reply(*anthropic_reply("One"))
    async with await create_agent_session(extensions=[writer()]) as session:
        await session.prompt("/high")
        assert session.session_file
        path = session.session_file
    entries = read_all(path)
    kinds = [
        entry["data"]["kind"]
        for entry in entries
        if entry.get("customType") == "ppi.audit"
    ]
    assert kinds.count("thinking_level_changed") == 1
    at = entries.index(
        next(
            e
            for e in entries
            if e.get("customType") and e["data"]["kind"] == "thinking_level_changed"
        )
    )
    assert entries[at + 1]["type"] == "thinking_level_change"
    assert entries[at + 1]["thinkingLevel"] == "high"


async def test_a_continued_session_has_the_level_again(server: Any) -> None:
    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))
    async with await create_agent_session(extensions=[writer()]) as session:
        await session.prompt("/high")
        path = session.session_file
    async with await create_agent_session(session_file=path) as session:
        assert session.thinking_level == "high"
        await session.prompt("Go")
    assert levels(path) == ["medium", "high"]
    assert server.requests[-1].body.get("output_config") == {"effort": "high"}


async def test_the_level_in_use_again_records_nothing(server: Any) -> None:
    server.reply(*anthropic_reply("One"))
    async with await create_agent_session(extensions=[writer()]) as session:
        await session.prompt("/high")
        await session.prompt("/again")
        path = session.session_file
    assert levels(path) == ["medium", "high"]


async def test_an_unknown_level_raises_and_changes_nothing(server: Any) -> None:
    server.reply(*anthropic_reply("One"))
    async with await create_agent_session(extensions=[writer()]) as session:
        await session.prompt("/bad")
        assert session.thinking_level == "medium"
        path = session.session_file
    assert levels(path) == ["medium"]


async def test_a_running_request_keeps_its_level(server: Any) -> None:
    import asyncio

    from fake_server import MESSAGE_START, Barrier, anthropic_stop, anthropic_text

    barrier = Barrier()
    server.reply(
        *[MESSAGE_START, *anthropic_text(0, "Le", barrier), *anthropic_stop("end_turn")]
    )
    server.reply(*anthropic_reply("Two"))

    async def change_soon(session: Any) -> None:
        await asyncio.sleep(0.2)
        session.set_thinking_level("low")

    async with await create_agent_session(extensions=[writer()]) as session:
        ran: list[int] = []

        def listener(event: Any) -> None:
            if event["type"] == "turn_start" and not ran:
                ran.append(1)
                asyncio.create_task(change_soon(session))

        session.subscribe(listener)
        await session.prompt("/high")
        await session.wait_for_idle()
        await session.prompt("Once more")
    efforts = [request.body.get("output_config") for request in server.requests]
    assert efforts == [{"effort": "high"}, {"effort": "low"}]
    assert ran


async def test_a_new_session_has_the_default_level(server: Any) -> None:
    server.reply(*anthropic_reply("One"))
    async with await create_agent_session() as session:
        await session.prompt("Go")
        assert session.thinking_level == "medium"
    assert server.requests[0].body.get("output_config") == {"effort": "medium"}


async def test_a_level_that_the_model_lacks_is_recorded_when_it_counts(
    server: Any, settings: dict[str, Any]
) -> None:
    """As in pi, the effective level is what counts: no entry if it stays."""
    for _ in range(2):
        server.reply(*openai_reply("One"))
    async with await create_agent_session(
        extensions=[writer()], settings=settings, model="local/m"
    ) as session:
        # "medium" is the level that is wanted already; the unknown model gets it.
        await session.prompt("/medium")
        await session.wait_for_idle()
        assert session.thinking_level == "medium"
        path = session.session_file
        # An unknown model has every level but "minimal".
        await session.prompt("/high")
        assert session.thinking_level == "high"
        session.set_model("anthropic/claude-opus-5-6")
        # The model has the level, so nothing changes.
        assert session.thinking_level == "high"
    assert levels(path) == ["off", "medium", "high"]
    efforts = [request.body.get("reasoning_effort") for request in server.requests]
    assert efforts == ["medium", "high"]


async def test_the_default_level_of_an_unknown_model_can_be_chosen(
    server: Any, settings: dict[str, Any]
) -> None:
    """Nobody chose a level, so an unknown model is "off" until an extension does."""
    server.reply(*openai_reply("One"))
    async with await create_agent_session(
        extensions=[writer()], settings=settings, model="local/m"
    ) as session:
        assert session.thinking_level == "off"
        await session.prompt("/medium")
        await session.wait_for_idle()
        assert session.thinking_level == "medium"
        path = session.session_file
    sent = [request.body.get("reasoning_effort") for request in server.requests]
    assert sent == ["medium"]
    assert levels(path) == ["off", "medium"]


def test_the_real_ppi_asks_for_the_level_of_the_command(
    server: Any, tmp_path: Path, monkeypatch: Any
) -> None:
    """The scenario of the issue, run as a user would: with the real command."""
    import subprocess

    from test_cli import PPI

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    Path("level.py").write_text(
        "def extension(pi):\n"
        "    @pi.register_command('high')\n"
        "    def high(args, ctx):\n"
        "        pi.set_thinking_level('high')\n"
        "        pi.send_user_message('go')\n",
        encoding="utf-8",
    )
    Path("settings.json").write_text(
        json.dumps(
            {
                "providers": {
                    "local": {
                        "baseUrl": f"{server.url}/v1",
                        "api": "anthropic-messages",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))
    result = subprocess.run(
        [str(PPI), "-p", "-a", "-e", "level.py", "/high"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    [path] = (tmp_path / "home").rglob("*.jsonl")
    entries = [json.loads(line) for line in path.read_text().splitlines() if line]
    kinds = [
        entry["data"]["kind"]
        for entry in entries
        if entry.get("customType") == "ppi.audit"
    ]
    assert kinds == [
        "extensions_loaded",
        "thinking_level_changed",
        "user_message_sent",
    ]
    assert [
        e["thinkingLevel"] for e in entries if e.get("type") == "thinking_level_change"
    ] == ["medium", "high"]
    assert server.requests[-1].body.get("output_config") == {"effort": "high"}
