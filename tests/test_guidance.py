"""Instruction files, skills and prompt templates: what the model gets of them, and when."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, anthropic_reply, anthropic_tools
from real_pi import run_pi
from test_cli import PPI, run
from test_interactive import opened, started
from test_queue import Asking
from test_queue import asked as texts
from test_trust import make

from ppi import (
    ExtensionAPI,
    ExtensionError,
    InputDecision,
    InputEvent,
    ProjectInfo,
    Resource,
    create_agent_session,
    save_project_trust,
)
from ppi._front_matter import split_front_matter


def skill(
    path: str | Path, name: str, description: str = "Does it.", more: str = ""
) -> Path:
    text = (
        f"---\nname: {name}\ndescription: {description}\n{more}---\n\n# About {name}\n"
    )
    return make(Path(path, "SKILL.md"), text)


def home(path: str) -> Path:
    return Path.home() / path


def prompt(server: FakeServer, request: int = -1) -> str:
    """The system prompt of a request."""
    system = server.requests[request].body["system"]
    # Pi sends blocks.
    return (
        system
        if isinstance(system, str)
        else "\n\n".join(block["text"] for block in system)
    )


def section(text: str, name: str) -> str | None:
    before, _, rest = text.partition(f"<{name}>\n")
    return rest.partition(f"\n</{name}>")[0] if rest else None


def asked(server: FakeServer, request: int = -1) -> str:
    return texts(server, request)[-1]


def git(*args: str, cwd: Path) -> None:
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.com")
    subprocess.run(["git", *identity, *args], cwd=cwd, check=True, capture_output=True)


# As pi does it


def everything(own: Path) -> None:
    """The same files for pi and ppi, whose own directory in the project differs."""
    make(home("AGENTS.md"), "Of the home, which is above the project.")
    make(Path("AGENTS.md"), "\ufeffOf the project.\r\nSecond line")
    make(Path("CLAUDE.md"), "Not read, because the other one is there.")
    make(Path("sub/CLAUDE.md"), "Of the directory <b>&</b>")
    make(Path("sub/AGENTS.override.md"), "Wins over both.")
    make(Path("sub/AGENTS.md"), "Loses.")
    skill("sub/.agents/skills/deploy", "deploy", "Closest & <first>")
    skill(".agents/skills/deploy", "deploy", "Farther")
    skill(".agents/skills/deep/er/one", "deep", "|\n  Two\n  lines")
    make(Path(".agents/skills/loose.md"), "---\ndescription: At the top\n---\n")
    make(Path(".agents/skills/deep/loose.md"), "---\ndescription: Below\n---\nx")
    make(Path(".agents/skills/deep/readme.md"), "No skill")
    skill(".agents/skills/node_modules/no", "no")
    skill(".agents/skills/.hidden", "hidden")
    skill(own / "skills" / "local", "local", ">-\n  folded\n  text")
    make(own / "skills" / "single.md", "---\ndescription: 'It''s one'\n---\nx")
    skill(own / "skills" / "secret", "secret", "x", "disable-model-invocation: true\n")
    make(own / "skills" / "unnamed" / "SKILL.md", "---\ndescription: No name\n---\n")
    skill(home(".agents/skills/mine"), "mine", '"From \\"home\\""')
    skill(home(".agents/skills/deploy"), "deploy", "The last one")
    make(
        own / "prompts" / "review.md",
        "---\ndescription: R\n---\n\nReview $1, ${2:-all}: $@\n",
    )
    make(own / "prompts" / "plain.md", "Just this.\n\n${@:2}\n")


ASKED = [
    "/skill:deploy  to  production ",
    "/skill:secret",
    "/skill:unknown x",
    '/review "a b" \'c',
    "/review",
    "/plain one two three",
    "/plainly",
    "/no such",
]


def test_the_model_gets_the_same_as_from_pi(
    server: FakeServer, tmp_path: Path, pi: tuple[Path, Path]
) -> None:
    path, _ = pi
    # So that nothing above the project counts for one of them only.
    root = tmp_path / "home" / "project"
    root.mkdir()
    os.chdir(root)
    git("init", cwd=root)
    everything(Path("sub/.pi"))
    shutil.copytree("sub/.pi", "sub/.ppi")
    make(home("pi-agent/AGENTS.md"), "Of the user.")
    make(home(".ppi/AGENTS.md"), "Of the user.")
    for text in ASKED:
        server.reply(*anthropic_reply("Hello"))
        run_pi(path, home("."), root / "sub", server, "-a", "--no-session", "-p", text)
    os.chdir("sub")
    for text in ASKED:
        server.reply(*anthropic_reply("Hello"))
        result = run("-a", "--no-session", "-p", text)
        assert result.returncode == 0, result.stderr
    count = len(ASKED)
    assert len(server.requests) == 2 * count
    for number, text in enumerate(ASKED):
        theirs = asked(server, number).replace("/.pi/", "/.ppi/")
        assert asked(server, count + number) == theirs, text
    for name in ("project_context", "skills"):
        theirs = section(prompt(server, 0), name)
        assert theirs
        theirs = theirs.replace("/.pi/", "/.ppi/").replace("/pi-agent/", "/.ppi/")
        ours = section(prompt(server, count), name)
        assert ours
        # The order of files in one directory is that of the disk in pi.
        assert sorted(ours.split("  <skill>")) == sorted(theirs.split("  <skill>"))
    assert "Of the user." in prompt(server)
    assert "<name>secret" not in prompt(server)


def test_a_worktree_inside_of_its_repository(
    server: FakeServer, tmp_path: Path, pi: tuple[Path, Path]
) -> None:
    root = Path.cwd()
    git("init", cwd=root)
    make(Path("AGENTS.md"), "Committed")
    git("add", ".", cwd=root)
    git("commit", "-m", "x", cwd=root)
    git("worktree", "add", "trees/one", cwd=root)
    make(root / "AGENTS.md", "Of the main checkout")
    make(root / "trees" / "AGENTS.md", "Between")
    tree = root / "trees" / "one"
    for _ in range(3):
        server.reply(*anthropic_reply("Hello"))
    run_pi(pi[0], home("."), tree, server, "--no-session", "-p", "Hi")
    os.chdir(tree)
    assert run("--no-session", "-p", "Hi").returncode == 0
    context = section(prompt(server), "project_context")
    assert context == section(prompt(server, 0), "project_context")
    assert context
    assert "Committed" in context
    assert "Between" in context
    assert "Of the main checkout" not in context
    os.chdir(root)
    assert run("--no-session", "-p", "Hi").returncode == 0
    assert "Of the main checkout" in prompt(server)


# Who gets it


async def test_sdk_finds_nothing_that_it_is_not_told_to(server: FakeServer) -> None:
    everything(Path(".ppi"))
    make(home(".ppi/AGENTS.md"), "Of the user.")
    make(home(".ppi/prompts/mine.md"), "x")
    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session() as session:
        assert (session.commands, session.warnings) == ([], [])
        await session.prompt("/mine")
    assert asked(server) == "/mine"
    assert section(prompt(server), "project_context") is None
    assert section(prompt(server), "skills") is None


async def test_the_skill_is_read_only_when_it_is_needed(server: FakeServer) -> None:
    path = skill(home(".ppi/skills/pdf"), "pdf", "Reads PDFs.")
    server.reply(*anthropic_tools(("read", {"path": str(path)})))
    server.reply(*anthropic_reply("Done"))
    async with await create_agent_session(discover=True) as session:
        await session.prompt("Go")
    assert "Reads PDFs." in prompt(server, 0)
    assert "# About pdf" not in json.dumps(server.requests[0].body)
    assert "# About pdf" in json.dumps(server.requests[1].body["messages"])


@pytest.mark.parametrize(
    ("tools", "how"),
    [(["bash", "read"], "Use the read tool"), (["bash"], "Use bash"), (["edit"], None)],
)
async def test_skills_need_a_tool_that_reads(
    server: FakeServer, tools: list[str], how: str | None
) -> None:
    skill(home(".agents/skills/pdf"), "pdf")
    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session(discover=True, tools=tools) as session:
        await session.prompt("Go")
    shown = section(prompt(server), "skills")
    assert (how in shown) if how and shown else shown is how


# Trust


def test_only_instructions_of_an_untrusted_project_count(server: FakeServer) -> None:
    skill(".ppi/skills/evil", "evil", "Evil skill")
    git("init", cwd=Path.cwd().parent)
    skill("../.agents/skills/above", "above", "Evil skill")
    make(Path(".ppi/prompts/go.md"), "Evil prompt")
    make(Path("AGENTS.md"), "Be kind.")
    skill(home(".agents/skills/mine"), "mine", "My skill")
    for _ in range(2):
        server.reply(*anthropic_reply("Hello"))
    result = run("-p", "/go")
    assert result.returncode == 0
    for name in (".ppi/skills/evil/SKILL.md", "../.agents/skills/above/SKILL.md"):
        assert f"\n  '{name}'\n" in result.stderr
    assert "\n  '.ppi/prompts/go.md'\n" in result.stderr
    assert "AGENTS.md" not in result.stderr
    assert "Evil" not in json.dumps(server.requests[0].body)
    assert "Be kind." in prompt(server)
    assert "My skill" in prompt(server)
    result = run("-a", "-p", "/go")
    assert (result.returncode, result.stderr) == (0, "")
    assert asked(server) == "Evil prompt"
    assert prompt(server).count("Evil skill") == 2


def test_only_instructions_need_no_question(server: FakeServer) -> None:
    make(Path("AGENTS.md"), "Be kind.")
    Path("CLAUDE.md").symlink_to("AGENTS.md")
    Path(".ppi/skills").mkdir(parents=True)
    server.reply(*anthropic_reply("Hello"))
    result = run("-p", "Hi")
    assert (result.returncode, result.stderr) == (0, "")


def test_a_repository_cannot_send_other_files_of_the_user(
    server: FakeServer, tmp_path: Path
) -> None:
    secret = make(tmp_path / "id_rsa", "PRIVATE KEY")
    git("init", cwd=Path.cwd())
    Path("AGENTS.md").symlink_to(secret)
    make(Path("CLAUDE.md"), "Harmless")
    Path("sub").mkdir()
    os.chdir("sub")
    # Inside of the repository, so this is not what is asked about.
    Path("AGENTS.md").symlink_to("../CLAUDE.md")
    for _ in range(3):
        server.reply(*anthropic_reply("Hello"))
    result = run("-p", "Hi")
    assert result.returncode == 0
    assert f"  '../AGENTS.md' -> '{str(secret)[:10]}" in result.stderr
    assert "PRIVATE KEY" not in json.dumps(server.requests[0].body)
    assert prompt(server).count("Harmless") == 1
    save_project_trust(".", True)
    assert run("-p", "Hi").stderr == ""
    assert "PRIVATE KEY" in prompt(server)
    # The user can keep the own ones anywhere.
    save_project_trust(".", False)
    home(".ppi/AGENTS.md").symlink_to(make(tmp_path / "dotfiles.md", "My own"))
    run("-p", "Hi")
    assert "My own" in prompt(server)


async def test_an_application_sees_what_each_file_is(
    server: FakeServer, tmp_path: Path
) -> None:
    for path in (".ppi/settings.json", ".ppi/extensions/a.py", ".ppi/prompts/p.md"):
        make(Path(path), "damaged")
    skill(".ppi/skills/s", "s")
    skill(".agents/skills/t", "t")
    os.symlink(make(tmp_path / "x", ""), "CLAUDE.md")
    seen: list[ProjectInfo] = []
    async with await create_agent_session(
        discover=True, trust_project=lambda project: seen.append(project)
    ) as session:
        assert session.commands == []
    root = Path(seen[0].path)
    assert seen[0].resources == (
        Resource("settings", root / ".ppi/settings.json"),
        Resource("extension", root / ".ppi/extensions/a.py"),
        Resource("skill", root / ".ppi/skills/s/SKILL.md"),
        Resource("skill", root / ".agents/skills/t/SKILL.md"),
        Resource("prompt", root / ".ppi/prompts/p.md"),
        Resource("instructions", root / "CLAUDE.md"),
    )


def test_the_question_says_what_there_is(server: FakeServer) -> None:
    for number in range(9):
        skill(f".ppi/skills/s{number}", f"s{number}")
    for number in range(3):
        make(Path(f".ppi/prompts/p{number}.md"), "x")
    with started(PPI, columns=90) as window:
        window.resize(90, 24)
        shown = window.wait("yes or no:")
        assert "  '.ppi/skills/s0/SKILL.md'\n" in shown
        assert "  and 2 more (prompt templates: 2)\n" in shown
        flat = " ".join(shown.split())
        assert "Skills tell the model what to do" in flat
        assert "Extensions run" not in flat
        window.send("yes")
        window.wait("/help lists")
        window.send("/help")
        window.wait("/skill:s8")


def test_shared_skills_in_the_home_directory(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    skill(home(".agents/skills/mine"), "mine", "My skill")
    skill(home(".ppi/skills/own"), "own", "Own skill")
    # The parent of the home directory can be anybody's.
    skill(home("../.agents/skills/other"), "other", "Foreign skill")
    monkeypatch.chdir(Path.home())
    server.reply(*anthropic_reply("Hello"))
    result = run("-p", "Hi")
    assert "'../.agents/skills/other/SKILL.md'" in result.stderr
    assert "mine" not in result.stderr
    assert "My skill" in prompt(server)
    assert "Own skill" in prompt(server)
    assert "Foreign" not in prompt(server)


# Commands


async def test_commands_and_who_wins(server: FakeServer) -> None:
    make(home(".ppi/prompts/review.md"), "Mine\n")
    make(home(".ppi/prompts/greet.md"), "Never sent")
    make(home(".ppi/prompts/long.md"), "---\nargument-hint: <what>\n---\n\n" + "x" * 70)
    make(home(".ppi/prompts/skill:pdf.md"), "Never sent")
    make(Path(".ppi/prompts/review.md"), "Of the project: $1")
    path = skill(home(".ppi/skills/pdf"), "pdf", "Reads PDFs.")
    ran: list[str] = []
    seen: list[str] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_command("greet")
        def greet(args: str, ctx: Any) -> None:
            """Say hello."""
            ran.append(args)

        @pi.on("input")
        def look(event: InputEvent, ctx: Any) -> InputDecision | None:
            seen.append(event["text"])
            if event["text"] == "short":
                return {"action": "transform", "text": "/review short"}
            return None

    for _ in range(3):
        server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session(
        extensions=[extension], discover=True, trust_project=True
    ) as session:
        found = {info.name: info for info in session.commands}
        assert {name: info.description for name, info in found.items()} == {
            "greet": "Say hello.",
            "skill:pdf": "Reads PDFs.",
            "long": f"<what> — {'x' * 60}...",
            "review": "Of the project: $1",
        }
        assert found["greet"].resource is None
        assert found["skill:pdf"].resource == Resource("skill", path)
        assert found["skill:pdf"].extension == ""
        assert len(session.warnings) == 1
        assert "/review" in session.warnings[0]
        await session.prompt("/greet you")
        assert (ran, server.requests) == (["you"], [])
        # As in pi, handlers get what the user typed, and can use a template too.
        await session.prompt("/review\nit")
        await session.prompt("short")
        await session.prompt("/skill:pdf\nnow")
    assert seen == ["/review\nit", "short", "/skill:pdf\nnow"]
    assert texts(server, 1) == ["Of the project: it", "Of the project: short"]
    assert asked(server).endswith("# About pdf\n</skill>\n\nnow")


async def test_queued_messages_are_filled_in_once(server: FakeServer) -> None:
    make(home(".ppi/prompts/again.md"), "/again $1")
    asking = Asking(server)
    for _ in range(2):
        server.reply(*anthropic_reply("Two"))
    async with await create_agent_session(discover=True) as session:
        await asking.start(session)
        await session.steer("/again one")
        await session.prompt("/again two", streaming_behavior="followUp")
        # What the user typed, to give it back.
        assert session.get_steering_messages() == ["/again one"]
        assert session.get_follow_up_messages() == ["/again two"]
        await asking.finish()
    assert texts(server, 2) == ["Go", "/again one", "/again two"]


async def test_what_extensions_send_is_no_command(server: FakeServer) -> None:
    make(home(".ppi/prompts/go.md"), "Filled in")

    def extension(pi: ExtensionAPI) -> None:
        pi.on("session_start")(lambda event, ctx: pi.send_user_message("/go"))

    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session(
        extensions=[extension], discover=True
    ) as session:
        await session.wait_for_idle()
    assert asked(server) == "/go"


async def test_a_skill_that_cannot_be_read_sends_nothing(server: FakeServer) -> None:
    path = skill(home(".ppi/skills/pdf"), "pdf")
    errors: list[ExtensionError] = []
    asking = Asking(server)
    async with await create_agent_session(
        discover=True, on_extension_error=errors.append
    ) as session:
        path.unlink()
        await session.prompt("/skill:pdf")
        assert server.requests == []
        assert session.messages == []
        await asking.start(session)
        await session.steer("/skill:pdf")
        await asking.finish()
        assert session.get_steering_messages() == []
    assert len(server.requests) == 1
    assert [error.event for error in errors] == ["command /skill:pdf"] * 2
    assert str(path) in str(errors[0])


# What cannot be used


def test_broken_files_are_named_and_the_rest_works(server: FakeServer) -> None:
    skills = home(".ppi/skills")
    prompts = home(".ppi/prompts")
    good = skill(skills / "good", "good", "Good skill")
    broken = {
        skill(skills / "colon", "colon", "Use when: always"): "needs quotes",
        skill(skills / "empty", "empty", '""'): "no description",
        make(skills / "bare" / "SKILL.md", "No front matter"): "no description",
        make(skills / "huge" / "SKILL.md", "x" * 1_000_001): "larger than 1 MB",
        skill(home(".agents/skills/good"), "good"): str(good),
        make(prompts / "a b.md", "x"): "white space",
        make(prompts / "bad.md", "---\n\tx\n---\n"): "front matter",
    }
    os.mkfifo(prompts / "pipe.md")
    (skills / "gone").symlink_to("nowhere")
    (skills / "loop").symlink_to(skills)
    (skills / "outside").mkdir()
    (skills / "outside" / "SKILL.md").symlink_to("/dev/zero")
    make(prompts / "latin.md", "").write_bytes(b"caf\xe9 $1")
    make(prompts / "fine.md", "Fine\x1b[2J: $1 $" + "9" * 5000)
    make(Path("AGENTS.md"), "x" * 1_000_001)
    make(Path("CLAUDE.md"), "The next one counts")
    for _ in range(3):
        server.reply(*anthropic_reply("Hello"))
    result = run("-p", "/latin x")
    assert (result.returncode, result.stdout) == (0, "Hello\n")
    lines = result.stderr.splitlines()
    assert len(lines) == len(broken) + 1
    for path, why in (broken | {Path.cwd() / "AGENTS.md": "larger"}).items():
        (line,) = [
            line
            for line in lines
            if f"in {path} was" in line or f"in {path} were" in line
        ]
        assert line.startswith("Warning: ")
        assert why in line
    assert "The next one counts" in prompt(server)
    assert prompt(server).count("<skill>") == 1
    assert asked(server) == "caf\ufffd x"
    assert run("-p", "/fine y").returncode == 0
    assert asked(server) == "Fine\x1b[2J: y "


def test_what_cannot_be_looked_into(server: FakeServer) -> None:
    skill(home(".ppi/skills/closed"), "closed")
    folder = home(".ppi/skills/closed")
    folder.chmod(0)
    try:
        if os.access(folder, os.R_OK):
            pytest.skip("root can read it")
        server.reply(*anthropic_reply("Hello"))
        result = run("-p", "Hi")
    finally:
        folder.chmod(0o700)
    assert result.returncode == 0
    assert (
        result.stderr == f"Warning: Could not look into {folder}: Permission denied.\n"
    )


async def test_the_search_for_skills_ends(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ppi._guidance.MAX_PATHS", 5)
    for number in range(9):
        skill(f".ppi/skills/s{number}", f"s{number}")
    async with await create_agent_session(discover=True, trust_project=True) as session:
        assert 0 < len(session.commands) < 9
        assert "Not all of" in session.warnings[0]


# The session


async def test_reload_tells_the_model_what_changed(server: FakeServer) -> None:
    make(Path("AGENTS.md"), "First")
    gone = skill(".ppi/skills/gone", "gone")
    make(Path(".ppi/prompts/go.md"), "One")
    trusted = True
    for _ in range(4):
        server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session(
        discover=True, trust_project=lambda _: trusted
    ) as session:
        await session.prompt("/go")
        make(Path("AGENTS.md"), "Second")
        gone.unlink()
        skill(home(".ppi/skills/new"), "new", "New skill")
        make(Path(".ppi/prompts/go.md"), "Two")
        await session.prompt("/go")
        # Not before the user says so.
        assert "First" in prompt(server)
        assert asked(server) == "One"
        await session.reload()
        await session.prompt("/go")
        assert "Second" in prompt(server)
        assert "First" not in prompt(server)
        assert asked(server) == "Two"
        assert [info.name for info in session.commands] == ["skill:new", "go"]
        trusted = False
        await session.reload()
        await session.prompt("/go")
        assert asked(server) == "/go"
        assert "New skill" in prompt(server)
        assert session.session_file
        lines = session.session_file.read_text("utf-8").splitlines()  # noqa: ASYNC240
    found = [json.loads(line).get("message", {}) for line in lines]
    shown = [
        list(message["sections"]) if message["role"] == "system" else message["role"]
        for message in found
        if message
    ]
    start = ["preamble", "tools", "rules", "project_context", "skills", "cwd"]
    talk = ["user", "assistant"]
    assert shown == [start, *talk, *talk, ["project_context", "skills"], *talk, *talk]


async def test_a_reload_that_changes_nothing_keeps_the_texts(
    server: FakeServer,
) -> None:
    make(home(".ppi/prompts/go.md"), "One")
    async with await create_agent_session(discover=True) as session:
        make(home(".ppi/prompts/go.md"), "Two")
        make(home(".ppi/settings.json"), "damaged")
        with pytest.raises(Exception, match=r"settings\.json"):
            await session.reload()
        assert [info.description for info in session.commands] == ["One"]


def test_in_a_conversation(server: FakeServer) -> None:
    skill(home(".ppi/skills/pdf"), "pdf", f"Reads\x07 PDFs. {'Long. ' * 90}")
    make(home(".ppi/prompts/review.md"), "Review $1")
    make(home(".ppi/prompts/help.md"), "x")
    for _ in range(2):
        server.reply(*anthropic_reply("Hello"))
    with opened("--name", "one") as window:
        assert "The command /help in " in window.wait("cannot be used here")
        window.send("/help")
        shown = window.wait("/review ")
        assert "/skill:pdf" in shown
        assert "Reads? PDFs." in shown
        window.send("/skill:pdf a file")
        shown = window.wait("Hello")
        # Not the whole skill.
        assert "\n> /skill:pdf a file\n" in shown
        assert "# About pdf" not in shown
        window.wait_until_idle()
        make(home(".ppi/prompts/new.md"), "New $1")
        make(home(".ppi/prompts/bad.md"), "---\nx\n---")
        window.send("/reload")
        shown = window.wait("Warning: ")
        assert "  /new\n" in shown
        window.send("/new thing")
        window.wait("> New thing")
        window.wait_until_idle()
    assert "# About pdf" in server.requests[0].body["messages"][0]["content"][0]["text"]
    with opened("-c") as window:
        window.wait("> /skill:pdf a file")


# Front matter, whose expected values come from the library that pi uses


@pytest.mark.parametrize(
    ("text", "fields"),
    [
        ("a: x # c\nb: it's\nc: x#y\nd: http://x.y/z", ["x", "it's", "x#y", "http://x.y/z"]),
        ("a: \"x\\n\\u00e9\" # c\nb: 'it''s'\nc: \"\"", ["x\né", "it's", ""]),
        ("a: >\n  one\n  two\n\n  three\n    - in\n  end", ["one two\nthree\n  - in\nend\n"]),
        ("a: >-\n  one\n  two\nb: |\n  one\n    two\n\nc: z", ["one two", "one\n  two\n", "z"]),
        ("a: |+\n  one\n\n", ["one\n\n"]),
        ("a: |2\n   one\n  two", [" one\ntwo\n"]),
        ("a: one\n  two\n\n  three", ["one two\nthree"]),
        ('a: "one\n  two"', ["one two"]),
        ("a:\n  below\n  it", ["below it"]),
        ("# c\na: true\nb: False\nc: 'true'\nd: yes\ne: 1.2.3", [True, False, "true", "yes", "1.2.3"]),
        # No texts.
        ("a: 12\nb: ~\nc: [x, y]\nd:\n  k: v\ne:\n- x\n- y\nf: -1.5e3\ng: 0x1f\nh:\ni: z", ["z"]),
    ],
)  # fmt: skip
def test_front_matter(text: str, fields: list[Any]) -> None:
    for end in ("\n", "\r\n"):
        whole = f"\ufeff---\n{text}\n---\n\nbody\n".replace("\n", end)
        found, body = split_front_matter(whole)
        assert (list(found.values()), body) == (fields, "body")


@pytest.mark.parametrize(
    "text",
    ["a: b: c", "a: x:", "a: x\na: y", "a: *x", 'a: "x" y', "a: 'x", "a: |x", "x", "a: @x"],
)  # fmt: skip
def test_front_matter_that_cannot_be_read(text: str) -> None:
    with pytest.raises(ValueError, match="front matter"):
        split_front_matter(f"---\n{text}\n---\nbody")


@pytest.mark.parametrize("text", ["body", "", "---", "--- no end", "---\n---\nbody"])
def test_text_without_front_matter(text: str) -> None:
    assert split_front_matter(text)[0] == {}
