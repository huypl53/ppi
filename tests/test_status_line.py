"""How full the context is: for applications and extensions, and in the status line."""

import json
import time
from pathlib import Path
from typing import Any

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply, anthropic_tools
from test_cli import PPI
from test_compaction import history
from test_interactive import ACME, Window, started

from ppi import (
    AgentEvent,
    ContextUsage,
    ExtensionAPI,
    ExtensionContext,
    ToolContext,
    ToolResult,
    create_agent_session,
)

HAIKU, SONNET = "anthropic/claude-haiku-5-5", "anthropic/claude-sonnet-5-6"


def using(tokens: int, parts: list[Any]) -> list[Any]:
    """The answer, after which the provider has counted this many tokens."""
    count = '"input_tokens": 25'
    assert count in parts[0]
    # The others are cached, or of the answer.
    return [parts[0].replace(count, f'"input_tokens": {tokens - 20}'), *parts[1:]]


def windows(haiku: int, sonnet: int = 100_000, **more: object) -> dict[str, Any]:
    models = [
        {"id": HAIKU.partition("/")[2], "contextWindow": haiku},
        {"id": SONNET.partition("/")[2], "contextWindow": sonnet},
    ]
    return {"providers": {"anthropic": {"models": models}}, **more}


def save(settings: dict[str, Any]) -> None:
    path = Path.home() / ".ppi" / "settings.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(settings), encoding="utf-8")


def status(window: Window) -> str:
    return window.text.rpartition("\n")[2]


def color(window: Window, text: str) -> str:
    """That of a text in the status line."""
    row = len(window.text.split("\n")) - 1
    return window._screen.buffer[row][status(window).index(text)].fg


async def test_it_is_what_the_next_request_would_have(server: FakeServer) -> None:
    seen: list[ContextUsage] = []

    def spy(pi: ExtensionAPI) -> None:
        @pi.register_tool
        def delegate(ctx: ToolContext) -> ToolResult:
            """Let somebody else work, who needs many tokens."""
            seen.append(ctx.context_usage)
            zero = {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}
            cost = {**zero, "total": 1.0}
            usage: Any = {**zero, "input": 5000, "totalTokens": 5000, "cost": cost}
            return {"content": [{"type": "text", "text": "x" * 400}], "usage": usage}

    server.reply(*using(2000, anthropic_tools(("delegate", {}))))
    server.reply(*using(3000, anthropic_reply("Done")))
    async with await create_agent_session(
        model=HAIKU, settings=windows(10_000), extensions=[spy]
    ) as session:
        assert session.context_usage == {
            "tokens": None,
            "contextWindow": 10_000,
            "percent": None,
        }
        after_tool: list[ContextUsage] = []

        def listen(event: AgentEvent) -> None:
            if event["type"] == "message_end" and (
                event["message"]["role"] == "toolResult"
            ):
                after_tool.append(session.context_usage)

        session.subscribe(listen)
        await session.prompt("Go")
        assert seen == [{"tokens": 2000, "contextWindow": 10_000, "percent": 20.0}]
        assert after_tool[0]["tokens"] == 2100
        assert session.context_usage["tokens"] == 3000
        # What the tool used counts only here.
        assert session.usage["totalTokens"] == 10_000
        session.set_model(SONNET)
        assert session.context_usage["percent"] == 3.0


async def test_context_of_an_extension_follows_a_compaction(
    server: FakeServer, tmp_path: Path
) -> None:
    seen: list[ContextUsage] = []

    def spy(pi: ExtensionAPI) -> None:
        @pi.register_command("shorten")
        def shorten(args: str, ctx: ExtensionContext) -> None:
            seen.append(ctx.context_usage)
            ctx.compact(on_complete=lambda _: seen.append(ctx.context_usage))

    after: list[int] = []

    def listen(event: AgentEvent) -> None:
        if event["type"] == "compaction_end" and "result" in event:
            after.append(event["result"].get("estimatedTokensAfter", 0))

    server.reply(*using(30_000, anthropic_reply("Four")))
    server.reply(*anthropic_reply("Summary"))
    async with await create_agent_session(
        session_file=history(tmp_path), extensions=[spy]
    ) as session:
        session.subscribe(listen)
        await session.prompt("Fourth")
        await session.prompt("/shorten")
        await session.wait_for_idle()
        assert session.context_usage["tokens"] == after[0]
    assert [usage["tokens"] for usage in seen] == [30_000, after[0]]


async def test_unknown_window_has_no_share(server: FakeServer) -> None:
    server.reply(*using(2000, anthropic_reply("Hello")))
    async with await create_agent_session(model="anthropic/claude-new") as session:
        await session.prompt("Hi")
        assert session.context_usage == {
            "tokens": 2000,
            "contextWindow": None,
            "percent": None,
        }


@pytest.mark.parametrize(
    ("tokens", "share", "expected"),
    [
        (6_999, "context 69%", "default"),
        (7_200, "context 72%", "brown"),
        (9_100, "context 91%", "red"),
    ],
)
def test_share_is_colored_and_goes_last(
    server: FakeServer, tokens: int, share: str, expected: str
) -> None:
    save(windows(10_000, compaction={"enabled": False}))
    server.reply(*using(tokens, anthropic_reply("Hello")))
    with started(PPI, "--model", HAIKU, "--thinking", "high", columns=120) as window:
        window.wait(HAIKU)
        assert "context" not in status(window)
        window.send("Hi")
        window.wait("Hello")
        window.wait_until_idle()
        most = f"{HAIKU} · high · {share} of 10k"
        assert status(window).startswith(f"{most} · {tokens:,} tokens · $0.")
        assert color(window, share) == expected
        assert color(window, "tokens") == "default"
        for columns, start, end in [
            (75, f"{most} · $0.", ""),
            (60, most, most),
            (50, f"{HAIKU} · {share} of 10k", "10k"),
            (40, f"{HAIKU} · {share}", share),
            (39, HAIKU, HAIKU),
        ]:
            window.resize(columns)
            window.type("x")
            window.wait(
                lambda _, start=start, end=end: (
                    status(window).startswith(start) and status(window).endswith(end)
                )
            )


def test_share_fits_the_present_state(server: FakeServer, tmp_path: Path) -> None:
    save(windows(50_000))
    path = history(tmp_path)
    server.reply(*using(30_000, anthropic_reply("Four")))
    server.reply(*anthropic_reply("Summary"))
    with started(PPI, "--session", path, "--model", HAIKU) as window:
        window.wait("context 0% of 50k")
        window.send("Fourth")
        window.wait("context 60% of 50k")
        window.wait_until_idle()
        window.send(f"/model {SONNET}")
        window.wait("context 30% of 100k")
        save(windows(50_000, 200_000))
        window.send("/reload")
        window.wait("context 15% of 200k")
        window.wait_until_idle()
        window.send("/compact")
        window.wait("Summarized the older part")
        window.wait("context 10% of 200k")
        window.wait_until_idle()
        window.send("/quit")
        assert window.leave() == 0
    with started(PPI, "-c") as window:
        window.wait("context 10% of 200k")


def test_share_follows_each_answer(server: FakeServer) -> None:
    save(windows(100_000))
    first, second = Barrier(), Barrier()
    server.reply(*using(10_000, anthropic_tools(("bash", {"command": "echo 1"}))))
    server.reply(
        first,
        *using(20_000, anthropic_tools(("bash", {"command": "echo 2"}), first_id=1)),
    )
    server.reply(second, *using(30_000, anthropic_reply("Done")))
    with started(PPI, "--model", HAIKU) as window:
        window.wait(HAIKU)
        window.send("Go")
        assert "Working" in window.wait("context 10% of 100k")
        first.release()
        assert "Working" in window.wait("context 20% of 100k")
        second.release()
        window.wait("context 30% of 100k")


def test_unknown_window_shows_only_the_tokens() -> None:
    Path("acme.py").write_text(ACME, encoding="utf-8")
    with started(PPI, "-e", "acme.py", "--model", "acme/two") as window:
        window.wait("/help lists the commands")
        window.send("Hi")
        window.wait("acme/two · context 1.0k · 1,000 tokens · unknown cost")


QUESTION = """
def extension(pi):
    @pi.on("tool_call")
    async def ask(event, ctx):
        await ctx.ui.input("Which one?")
"""


def test_seconds_go_on_only_while_the_agent_works(server: FakeServer) -> None:
    Path("ask.py").write_text(QUESTION, encoding="utf-8")
    answers, last = Barrier(), Barrier()
    server.reply(*anthropic_tools(("bash", {"command": "echo 1"})))
    server.reply(*anthropic_reply("On", answers, "e"))
    server.reply(*anthropic_reply("Tw", last, "o"))
    with started(PPI, "-e", "ask.py") as window:
        window.wait("anthropic/")
        window.send("Hi")
        window.wait("Enter to answer")
        assert "Waiting for you · " in status(window)
        time.sleep(2)
        window.send("this")
        # Nothing arrives now, and the time of the question does not count.
        for seconds in range(1, 4):
            window.wait(f"Working {seconds} s, Ctrl-C to stop")
        answers.release()
        window.wait("One\n")
        window.wait_until_idle()
        time.sleep(1.1)
        window.send("Again")
        window.wait("Working 0 s")
        window.wait("Working 1 s")
        last.release()
        window.wait("Two\n")
        assert "Working" not in window.wait_until_idle()
