"""The examples of the documentation, taken from it, so that they cannot drift apart.

Those that install something are in `test_acceptance.py`, and that of the audit in
`test_audit.py`.
"""

import json
import os
import re
import shlex
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from fake_server import (
    FakeServer,
    anthropic_reply,
    anthropic_tools,
    openai_reply,
)
from test_builtin import entries, put, results, settings, tool_names
from test_cli import PPI, run
from test_interactive import opened

from ppi import (
    ExtensionAPI,
    PpiError,
    create_agent_session,
    save_project_trust,
)

ROOT = Path(__file__).parent.parent
ONLINE = "https://github.com/huypl53/ppi/blob/master/"

EXAMPLES = {
    "README.md": {"sh": 1},
    "docs/first-use.md": {"json": 2, "markdown": 1, "sh": 3},
    "docs/extensions.md": {"python": 2, "sh": 3},
    "docs/packages.md": {"sh": 2, "text": 2, "toml": 1},
    "docs/sdk.md": {"python": 4},
    "docs/reference/audit.md": {"sh": 1, "json": 1},
    "docs/reference/built-in-extensions.md": {"json": 5, "markdown": 2},
    "docs/reference/child-sessions.md": {"python": 3},
    "docs/reference/extensions.md": {"python": 2},
    "docs/reference/running.md": {"sh": 1},
}


def _fenced(file: Path) -> list[tuple[str, str]]:
    text = file.read_text("utf-8")
    return re.findall(r"^```(\w*)\n(.*?)^```$", text, re.DOTALL | re.MULTILINE)


def examples(file: str, language: str) -> list[str]:
    return [code for kind, code in _fenced(ROOT / file) if kind == language]


def shell(script: str, path: str = "") -> subprocess.CompletedProcess[str]:
    """Run it as a user does, but stop at the first error."""
    return subprocess.run(
        ["bash", "-ec", script],
        env=os.environ | {"PATH": path or f"{PPI.parent}:{os.environ['PATH']}"},
        stdin=subprocess.DEVNULL,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )


def program(code: str, typed: str = "") -> str:
    put("program.py", code)
    done = subprocess.run(
        [sys.executable, "program.py"],
        input=typed,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert (done.returncode, done.stderr) == (0, "")
    return done.stdout


def git(*args: str) -> str:
    who = ("-c", "user.name=a", "-c", "user.email=a@example.com")
    command = ["git", *who, "-c", "commit.gpgsign=false", *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def test_every_example_has_a_test() -> None:
    """If this fails, write a test for the new example, and then count it above."""
    files = [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]
    files += (ROOT / "docs" / "reference").glob("*.md")
    found = {
        str(file.relative_to(ROOT)): dict(Counter(kind for kind, _ in _fenced(file)))
        for file in files
    }
    assert {file: kinds for file, kinds in found.items() if kinds} == EXAMPLES


def test_links_lead_somewhere() -> None:
    files = [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]
    files += (ROOT / "docs" / "reference").glob("*.md")
    for file in files:
        # PyPI shows the README too, so its links are whole addresses.
        text = file.read_text("utf-8").replace(f"]({ONLINE}", "](")
        for link in re.findall(r"\]\((?!http)([^)]+)\)", text):
            path, _, anchor = link.partition("#")
            target = file.parent / path if path else file
            assert target.exists(), f"{file}: {link}"
            if anchor:
                titles = re.findall(r"(?m)^#+ (.+)$", target.read_text("utf-8"))
                anchors = [
                    re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
                    for title in titles
                ]
                assert anchor in anchors, f"{file}: {link}"


# First use


def test_models_in_the_settings(server: FakeServer) -> None:
    example, _ = examples("docs/first-use.md", "json")
    assert "http://localhost:11434" in example
    put(settings(), example.replace("http://localhost:11434", server.url))
    server.reply(*openai_reply("Hello"))
    done = run("-p", "Hi")
    assert (done.returncode, done.stdout, done.stderr) == (0, "Hello\n", "")
    assert server.requests[0].path == "/v1/chat/completions"
    assert server.requests[0].body["model"] == "qwen3-coder"


def test_go_on_later(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Two"))
    server.reply(*anthropic_reply("Fixed"))
    done = shell(examples("docs/first-use.md", "sh")[0])
    assert (done.returncode, done.stdout, done.stderr) == (0, "Two\nFixed\n", "")
    first, second = (json.dumps(r.body["messages"]) for r in server.requests)
    assert "Which tests fail?" in first
    assert "Which tests fail?" in second and "Fix the first one" in second


def test_a_prompt_template(server: FakeServer) -> None:
    (template,) = examples("docs/first-use.md", "markdown")
    put(Path.home() / ".ppi" / "prompts" / "review.md", template)
    server.reply(*anthropic_reply("Fine"))
    server.reply(*anthropic_reply("Fine"))
    done = shell(examples("docs/first-use.md", "sh")[1])
    assert (done.returncode, done.stderr) == (0, "")
    run("-p", "/review main.py")
    sent = [r.body["messages"][-1]["content"][-1]["text"] for r in server.requests]
    assert [text.strip() for text in sent] == [
        "Review main.py. Focus on error handling.",
        "Review main.py. Focus on correctness.",
    ]


def test_a_change_in_a_pipe(server: FakeServer) -> None:
    git("init", "-q")
    put("a.txt", "one\n")
    git("add", "a.txt")
    put("a.txt", "two\n")
    server.reply(*anthropic_reply("Fine"))
    done = shell(examples("docs/first-use.md", "sh")[2])
    assert (done.returncode, done.stdout, done.stderr) == (0, "Fine\n", "")
    sent = server.requests[0].body["messages"][0]["content"][0]["text"]
    assert sent.startswith("diff --git") and sent.endswith("+twoReview this change.")


def test_built_in_extensions_in_the_settings(server: FakeServer) -> None:
    put(settings(), examples("docs/first-use.md", "json")[1])
    server.reply(*anthropic_reply("Hello"))
    assert run("-p", "Hi").returncode == 0
    assert {"todo", "subagent"} <= set(tool_names(server))


def test_json_mode(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Found"))
    done = shell(examples("docs/reference/running.md", "sh")[0])
    assert (done.returncode, done.stderr) == (0, "")
    lines = [json.loads(line) for line in done.stdout.splitlines()]
    assert lines[0]["type"] == "session" and lines[0]["id"]
    assert lines[-1]["type"] == "agent_settled"
    assert tool_names(server) == ["read", "bash"]
    assert "Only report, change nothing." in json.dumps(server.requests[0].body)


def example_with(setting: str) -> str:
    """The json example of the built-in extensions that sets `setting`, wherever it is."""
    (found,) = [
        code
        for code in examples("docs/reference/built-in-extensions.md", "json")
        if setting in code
    ]
    return found


def test_todo_without_reminders(server: FakeServer) -> None:
    put(settings(), example_with("todoReminders"))
    open_ = {"todos": [{"text": "Fix", "status": "pending"}]}
    server.reply(*anthropic_tools(("todo", open_)))
    server.reply(*anthropic_reply("Later"))
    done = run("-p", "Go")
    assert (done.returncode, done.stdout) == (0, "Later\n")


def test_a_loop_guard_limit_in_the_settings(server: FakeServer) -> None:
    """The example with `loopGuardLimit`: the fourth same call is blocked, not the third."""
    put(settings(), example_with("loopGuardLimit"))
    call = ("bash", {"command": "echo -n hi; echo"})
    server.reply(*anthropic_tools(call))
    server.reply(*anthropic_tools(call))
    server.reply(*anthropic_tools(call))
    server.reply(*anthropic_tools(call))
    server.reply(*anthropic_reply("Done"))
    done = run("-p", "Go")
    assert (done.returncode, done.stdout, done.stderr) == (0, "Done\n", "")
    told = [
        r.body["messages"][-1]["content"][0]["content"]
        for r in server.requests
        if r.body["messages"][-1]["role"] == "user"
        and r.body["messages"][-1]["content"][0]["type"] == "tool_result"
    ]
    assert told[:3] == ["hi\n", "hi\n", "hi\n"]
    # The limit is four: the fourth same call is the one that is blocked.
    assert len(told) == 4 and "fourth" in told[3] and "loop guard" in told[3]
    (path,) = Path.home().rglob("*.jsonl")
    lines = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    audit = [
        e["data"]
        for e in lines
        if e.get("customType") == "ppi.audit"
        and e["data"].get("kind") == "tool_blocked"
    ]
    assert len(audit) == 1 and audit[0]["extension"] == "builtin:loop_guard"


def test_an_agent_file(server: FakeServer) -> None:
    scout, _ = examples("docs/reference/built-in-extensions.md", "markdown")
    put(Path.home() / ".ppi" / "agents" / "scout.md", scout)
    task = {"agent": "scout", "task": "Find main"}
    server.reply(*anthropic_tools(("subagent", task)), to="Go")
    server.reply(*anthropic_reply("main.py:1"), to="Find main")
    server.reply(*anthropic_reply("Done"), to="Go")
    done = run("-e", "builtin:subagent", "-p", "Go")
    assert (done.returncode, done.stdout) == (0, "Done\n")
    child = server.requests[1].body
    assert child["model"] == "claude-haiku-5-5"
    assert [tool["name"] for tool in child["tools"]] == ["read", "bash"]
    assert "Search widely first" in json.dumps(child["system"])


# Extensions


def test_the_first_extension(server: FakeServer) -> None:
    put("my_extension.py", examples("docs/extensions.md", "python")[0])
    put("README.md", "one two three")
    calls = [
        ("count_words", {"path": "README.md"}),
        ("bash", {"command": "rm -rf README.md"}),
    ]
    server.reply(*anthropic_tools(*calls))
    server.reply(*anthropic_reply("Three"))
    done = shell(examples("docs/extensions.md", "sh")[0])
    assert (done.returncode, done.stdout, done.stderr) == (0, "Three\n", "")
    count, blocked = server.requests[1].body["messages"][-1]["content"]
    assert count["content"] == "3"
    assert blocked["content"] == "rm -rf is not allowed here."
    assert Path("README.md").exists()


def repository(remote: str) -> None:
    git("init", "-q", "-b", "dev")
    git("commit", "-q", "--allow-empty", "-m", "One")
    git("init", "-q", "--bare", "remote.git")
    git("remote", "add", remote, "remote.git")


def test_a_command_a_flag_and_a_question(server: FakeServer) -> None:
    repository("backup")
    put("push.py", examples("docs/extensions.md", "python")[1])
    call = ("bash", {"command": "git push backup HEAD:refs/heads/other"})
    server.reply(*anthropic_tools(call))
    server.reply(*anthropic_tools(call))
    server.reply(*anthropic_reply("Done"))
    program, *args = shlex.split(examples("docs/extensions.md", "sh")[2])
    assert program == "ppi"
    with opened(*args) as window:
        window.send("/push")
        window.wait("[new branch]")
        assert git("-C", "remote.git", "branch").split() == ["dev"]
        window.send("Go")
        window.wait("Enter to answer")
        assert "Let the agent push?\ngit push backup HEAD" in window.text
        window.send("n")
        window.wait("The user has not approved this.")
        window.wait("Enter to answer")
        window.send("y")
        window.wait("Done")
        window.wait_until_idle()
        window.send("/quit")
        assert window.leave() == 0
    assert git("-C", "remote.git", "branch").split() == ["dev", "other"]


def test_a_command_that_fails_and_a_question_without_a_user(server: FakeServer) -> None:
    put("push.py", examples("docs/extensions.md", "python")[1])
    done = run("-e", "push.py", "-p", "/push dev")
    assert done.returncode == 1
    assert "not a git repository" in done.stderr
    server.reply(*anthropic_tools(("bash", {"command": "echo git push > ran"})))
    server.reply(*anthropic_reply("Done"))
    assert run("-e", "push.py", "-p", "Go").returncode == 0
    (blocked,) = server.requests[-1].body["messages"][-1]["content"]
    assert blocked["content"] == "The user has not approved this."
    assert not Path("ran").exists()


def test_the_inputs_of_the_built_in_tools(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))
    run("-p", "Hi")
    declared = {}
    for tool in server.requests[0].body["tools"]:
        schema = tool["input_schema"]
        names = {*schema["properties"]}
        for value in schema["properties"].values():
            names |= {*value.get("items", {}).get("properties", {})}
        declared[tool["name"]] = (
            names,
            names - {*schema["properties"]} | {*schema["required"]},
        )
    text = (ROOT / "docs/reference/extensions.md").read_text("utf-8")
    documented = {}
    for name, inputs in re.findall(r"(?m)^\| `(\w+)` \| (.+) \|$", text):
        required, _, optional = inputs.partition("optionally")
        needed = {*re.findall(r"`(\w+)`", required)}
        documented[name] = needed | {*re.findall(r"`(\w+)`", optional)}, needed
    assert documented == declared


async def test_an_extension_that_acts_on_its_own(server: FakeServer) -> None:
    repository("origin")
    put("own.py", examples("docs/reference/extensions.md", "python")[0])
    code = "pi.on('agent_start')(lambda *_: pi.events.emit('budget:spent', None))"
    put("spend.py", f"def extension(pi):\n    {code}\n")
    for _ in range(2):
        server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session(
        extensions=["own.py", "spend.py"], on_extension_error=fail
    ) as session:
        await session.prompt("Hi")
    assert tool_names(server) == ["read", "bash"]
    asked = json.dumps([request.body["messages"] for request in server.requests])
    assert "The branch is dev" in asked
    assert "Sum up what you have." in asked
    (saved,) = [
        entry["data"]
        for entry in entries(session.session_file)
        if entry["type"] == "custom" and entry["customType"] == "my-extension"
    ]
    assert saved == {"branch": "dev"}


def fail(error: Exception) -> None:
    raise error


async def test_a_provider_of_an_extension(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = examples("docs/reference/extensions.md", "python")[1]
    assert "https://acme.example.com" in code
    put("acme.py", code.replace("https://acme.example.com", server.url))
    monkeypatch.setenv("ACME_KEY", "acme-key")
    server.reply('{"text": "Hel"}\n', '{"text": "lo"}\n')
    async with await create_agent_session(
        extensions=["acme.py"], model="acme/one", on_extension_error=fail
    ) as session:
        await session.prompt("Hi")
        assert session.last_assistant_text == "Hello"
        assert session.usage["cost"]["total"] == pytest.approx(0.00104)
        session.set_model("claude-opus-5-6")
        ask = ("second_opinion", {"question": "Really?"})
        server.reply(*anthropic_tools(ask))
        server.reply(*anthropic_reply("Yes"))
        server.reply(*anthropic_reply("Done"))
        await session.prompt("Sure?")
        assert results(session) == ["Yes"]
    assert server.requests[0].path == "/ask"
    assert server.requests[0].headers["authorization"] == "acme-key"
    assert server.requests[2].body["model"] == "claude-haiku-5-5"


async def test_a_tool_that_starts_a_child_session(server: FakeServer) -> None:
    put("explore.py", examples("docs/reference/child-sessions.md", "python")[0])
    call = ("explore", {"question": "Where is main?"})
    server.reply(*anthropic_tools(call), to="Go")
    server.reply(*anthropic_reply("In main.py"), to="Where is main?")
    server.reply(*anthropic_reply("Done"), to="Go")
    async with await create_agent_session(
        extensions=["explore.py"], on_extension_error=fail
    ) as session:
        await session.prompt("Go")
        assert results(session) == ["In main.py"]
    assert tool_names(server, 1) == ["read", "bash"]
    assert session.session_file
    assert len(list(session.session_file.with_suffix("").glob("*.jsonl"))) == 1


async def test_a_mode_that_holds_in_a_child_session(server: FakeServer) -> None:
    put("readonly.py", examples("docs/reference/child-sessions.md", "python")[1])
    async with await create_agent_session(
        extensions=["readonly.py"], on_extension_error=fail
    ) as session:
        for expected in ("hi\n", "Only read is allowed now."):
            server.reply(*anthropic_tools(("bash", {"command": "echo hi"})))
            server.reply(*anthropic_reply("Done"))
            async with await session.create_child_session() as child:
                await child.prompt("Go")
                assert results(child) == [expected]
            await session.prompt("/readonly")


async def test_a_child_session_that_is_kept(server: FakeServer) -> None:
    found: dict[str, Any] = {}
    exec(examples("docs/reference/child-sessions.md", "python")[2], found)
    put("readonly.py", examples("docs/reference/child-sessions.md", "python")[1])
    apis: list[ExtensionAPI] = []
    async with await create_agent_session(
        extensions=["readonly.py", lambda pi: apis.append(pi)],
        on_extension_error=fail,
    ) as session:
        child = await session.create_child_session()
        server.reply(*anthropic_reply("Because"))
        await found["ask_again"](apis[0], child, "Why?")
        assert child.last_assistant_text == "Because"
        await session.prompt("/readonly")
        with pytest.raises(PpiError, match=r"readonly\.py.* has changed what it"):
            await found["ask_again"](apis[0], child, "Why?")
    assert len(server.requests) == 1


# The SDK


def test_a_program_that_shows_the_answer(server: FakeServer) -> None:
    code = examples("docs/sdk.md", "python")[0]
    server.reply(*anthropic_reply("a and ", "b"))
    server.reply("No", status=401)
    answer, failure = program(code).splitlines()
    assert answer == "a and b"
    assert "401" in failure


def test_a_program_with_its_own_function(server: FakeServer) -> None:
    server.reply(*anthropic_tools(("price", {"item": "tea"})))
    server.reply(*anthropic_reply("It costs 3 euros."))
    assert program(examples("docs/sdk.md", "python")[1]) == "It costs 3 euros.\n"
    assert tool_names(server) == ["price"]
    (result,) = server.requests[1].body["messages"][-1]["content"]
    assert result["content"] == "3 euros"
    assert not (Path.home() / ".ppi").exists()


async def test_a_program_that_answers_questions(server: FakeServer) -> None:
    repository("origin")
    put("push.py", examples("docs/extensions.md", "python")[1])
    code = examples("docs/sdk.md", "python")[2]
    shown = program(code)
    assert "/push: Push a branch, or else the current one.\n" in shown
    assert "[new branch]" in shown
    # The command does not ask. What the agent runs does.
    calls = [
        ("bash", {"command": command})
        for command in ("git push origin dev", "git push origin dev --force")
    ]
    server.reply(*anthropic_tools(*calls))
    server.reply(*anthropic_reply("Done"))
    assert "/push dev" in code
    program(code.replace("/push dev", "Go"))
    allowed, refused = server.requests[1].body["messages"][-1]["content"]
    assert "up-to-date" in allowed["content"]
    assert refused["content"] == "The user has not approved this."


def test_a_program_that_asks_about_the_project(server: FakeServer) -> None:
    code = examples("docs/sdk.md", "python")[3]
    put(".ppi/extensions/mine.py", "def extension(pi): pass\n")
    shown = program(code, "\n")
    assert "extension: " in shown and "mine.py" in shown
    assert shown.endswith("[]\n")
    assert "mine" in program(code, "yes\n").splitlines()[-1]
    # Now it is remembered.
    assert "Load these files?" not in (shown := program(code))
    assert "mine" in shown
    save_project_trust(".", False)
    assert program(code).endswith("[]\n")
