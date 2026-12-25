"""An extension can read and set the thinking level, as it can set the model."""

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fake_server import Barrier, anthropic_reply, openai_reply
from test_cli import run
from test_sessions import read_all

from ppi import ExtensionAPI, create_agent_session


@pytest.fixture
def settings(server: Any, monkeypatch: Any) -> dict[str, Any]:
    """One OpenAI-compatible provider, `local`, served by the fake server."""
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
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

        @pi.register_command("low")
        def low(args: str, ctx: object) -> None:
            pi.set_thinking_level("low")
            pi.send_user_message("go")

        @pi.register_command("minimal")
        def minimal(args: str, ctx: object) -> None:
            pi.set_thinking_level("minimal")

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
    barrier = Barrier()
    server.reply(*anthropic_reply("One", barrier, "more"))
    server.reply(*anthropic_reply("Two"))
    async with await create_agent_session(thinking_level="high") as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        assert await asyncio.to_thread(barrier.reached.wait, 5)
        session.set_thinking_level("low")
        barrier.release()
        await prompt
        await session.prompt("Once more")
    efforts = [request.body.get("output_config") for request in server.requests]
    assert efforts == [{"effort": "high"}, {"effort": "low"}]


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
    server.reply(*anthropic_reply("One"))
    server.reply(*openai_reply("Two"))
    async with await create_agent_session(
        extensions=[writer()], settings=settings, model="anthropic/claude-opus-5-6"
    ) as session:
        await session.prompt("/low")
        await session.wait_for_idle()
        path = session.session_file
        assert path
        before = read_all(path)
        await session.prompt("/minimal")
        # Opus has no "minimal" and keeps "low": no entry, of the audit neither.
        assert session.thinking_level == "low"
        assert read_all(path) == before
        session.set_model("local/m")
        assert session.thinking_level == "minimal"
        await session.prompt("Go")
    assert server.requests[-1].body.get("reasoning_effort") == "minimal"
    assert levels(path) == ["medium", "low", "minimal"]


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
    server: Any, tmp_path: Path
) -> None:
    """The scenario of the issue, run as a user would: with the real command."""
    Path("level.py").write_text(
        "def extension(pi):\n"
        "    @pi.register_command('high')\n"
        "    def high(args, ctx):\n"
        "        pi.set_thinking_level('high')\n"
        "        pi.send_user_message('go')\n",
        encoding="utf-8",
    )
    server.reply(*anthropic_reply("One"))
    result = run("-p", "-a", "-e", "level.py", "/high")
    assert result.returncode == 0, result.stderr
    [path] = (tmp_path / "home").rglob("*.jsonl")
    entries = read_all(path)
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
    assert levels(path) == ["medium", "high"]
    [request] = server.requests
    assert request.body.get("output_config") == {"effort": "high"}
