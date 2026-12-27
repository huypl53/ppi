"""The built-in extensions that a child session gets: check, loop_guard, fallback and presets."""

import json
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, anthropic_reply, anthropic_tools
from test_builtin import put, settings, tool_names
from test_cli import run
from test_extension_events import until
from test_extension_ui import User
from test_subagent import delegate, files, outcomes

from ppi import ExtensionAPI, PpiError, create_agent_session

AGENTS = "builtin:subagent"
PASSED_ON = [
    f"builtin:{name}" for name in ("check", "loop_guard", "fallback", "presets")
]
STAY_OUT = [f"builtin:{name}" for name in ("todo", "subagent", "background", "trace")]
FIRST, SECOND = "claude-haiku-5-5", "claude-opus-5-6"
MODELS = {"fallbackModels": [f"anthropic/{FIRST}", f"anthropic/{SECOND}"]}
OVERLOADED = json.dumps({"error": {"message": "Overloaded"}})
CALL = ("bash", {"command": "echo hi"})


@pytest.mark.parametrize("how", ["settings", "extensions"])
async def test_which_ones_it_gets(server: FakeServer, how: str) -> None:
    names = [*STAY_OUT, *PASSED_ON]
    given = {"extensions": names}
    options: Any = {"settings": given} if how == "settings" else given
    async with await create_agent_session(**options) as session:
        assert session.extensions == names
        server.reply(*anthropic_reply("Hello"))
        async with await session.create_child_session() as child:
            assert child.extensions == PASSED_ON
            assert [one.name for one in child.commands] == ["preset"]
            await child.prompt("Hi")
            await child.reload()
            assert child.extensions == PASSED_ON
    assert tool_names(server) == ["read", "bash", "edit", "write"]
    (bash,) = (t for t in server.requests[0].body["tools"] if t["name"] == "bash")
    assert "background" not in bash["input_schema"]["properties"]


async def test_the_comparison_counts_for_them(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ppi._builtin import check

    original, loaded = check.extension, []

    def once(pi: ExtensionAPI) -> None:
        if not loaded:
            original(pi)
        loaded.append(pi)

    monkeypatch.setattr(check, "extension", once)
    async with await create_agent_session(extensions=["builtin:check"]) as session:
        with pytest.raises(PpiError, match='"builtin:check" has fewer tool_result'):
            await session.create_child_session()


@pytest.mark.parametrize("is_on", [True, False])
def test_a_sub_agent_reads_the_check(server: FakeServer, *, is_on: bool) -> None:
    put(settings(), {"checkCommands": {"*.py": "echo Wrong; exit 1"}})
    delegate(server, "Look")
    bad = ("write", {"path": "bad.py", "content": "def f(:\n"})
    server.reply(*anthropic_tools(bad), to="Look")
    server.reply(*anthropic_reply("Written"), to="Look")
    more = ["-e", "builtin:check"] if is_on else []
    result = run("-p", "Go", "-e", AGENTS, *more)
    assert (result.returncode, result.stdout) == (0, "Done\n"), result.stderr
    _, (child,) = files()
    assert ("ended with status 1:\\nWrong" in child.read_text("utf-8")) is is_on


@pytest.mark.parametrize("background", [False, True])
async def test_a_sub_agent_goes_on_with_the_fallback_model(
    server: FakeServer, *, background: bool
) -> None:
    task = {"agent": "general", "task": "Look", "background": background}
    server.reply(*anthropic_tools(("subagent", task)), to="Go")
    for _ in range(2):
        server.reply(*anthropic_reply("Done"), to="Go")
    for _ in range(4):
        server.reply(OVERLOADED, status=529, to="Look")
    server.reply(*anthropic_reply("Found"), to="Look")
    user = User()
    async with await create_agent_session(
        model=FIRST, extensions=[AGENTS, "builtin:fallback"], settings=MODELS, ui=user
    ) as session:
        await session.prompt("Go")
        if background:
            await until(lambda: any(m["role"] == "custom" for m in session.messages))
        await session.wait_for_idle()
        ends: list[Any] = [
            m
            for m in session.messages
            if m["role"] == "custom" or m["role"] == "toolResult"
        ]
        told = ends[-1]
        assert not told.get("isError")
        assert "Found" in told["content"][0]["text"]
        assert told["details"]["status"] == "done"
        assert told["details"]["model"] == f"anthropic/{SECOND}"
        assert session.model.id == FIRST
    asked = [r.body["model"] for r in server.requests if "Look" in _first(r.body)]
    assert asked == [FIRST] * 4 + [SECOND]
    assert any(
        text.startswith("[sub-agent general #1") and "keeps failing" in text
        for _, text in user.seen
        if text
    )


async def test_the_parent_reads_why_the_loop_guard_stopped_it(
    server: FakeServer,
) -> None:
    delegate(server, "Look")
    # In the last answer, a call beside it is stopped by the end of the run.
    for calls in ([CALL], [CALL], [CALL], [CALL], [CALL, ("read", {"path": "x"})]):
        server.reply(*anthropic_tools(*calls), to="Look")
    async with await create_agent_session(
        extensions=[AGENTS, "builtin:loop_guard"]
    ) as session:
        await session.prompt("Go")
        (told,) = outcomes(session)
    assert told["isError"] and told["details"]["status"] == "aborted"
    text = told["content"][0]["text"]
    assert "An extension stopped it. Its last call was blocked: The loop guard" in text
    assert "fifth call in a row" in text


def test_without_a_user_its_warnings_are_on_stderr(server: FakeServer) -> None:
    put(settings(), {"checkCommands": {"*.md": "no-such-linter"}})
    delegate(server, "Look")
    note = ("write", {"path": "a.md", "content": "Hi"})
    server.reply(*anthropic_tools(note), to="Look")
    server.reply(*anthropic_reply("Written"), to="Look")
    result = run("-p", "Go", "-e", AGENTS, "-e", "builtin:check")
    assert Path("a.md").exists()
    assert '[sub-agent general #1 "Look"] The check "no-such-linter"' in result.stderr


def _first(body: dict[str, Any]) -> str:
    return json.dumps(body["messages"][0])
