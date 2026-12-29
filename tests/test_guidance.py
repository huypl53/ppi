"""Instruction files, skills and prompt templates: what the model gets of them, and when."""

import json
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from contextlib import suppress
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
from ppi._front_matter import Field, split_front_matter
from ppi._project import Resources
from ppi.cli import as_typed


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
    assert prompt(server).count("Be kind.") == 1


def too_large(root: Path) -> Path:
    make(root / "AGENTS.md", "x" * 1_000_001)
    os.symlink(home("private"), root / "CLAUDE.md")
    return root


def unreadable(root: Path) -> Path:
    make(root / "AGENTS.md", "x").chmod(0)
    os.symlink(home("private"), root / "CLAUDE.md")
    return root


def link_to_the_own_directory(root: Path) -> Path:
    home(".ppi").mkdir()
    os.symlink(home(".ppi"), root / ".ppi")
    os.symlink(home("private"), root / "AGENTS.md")
    return root


def from_a_submodule(root: Path) -> Path:
    os.symlink(home("private"), root / "AGENTS.md")
    make(root / "sub" / ".git", "gitdir: ../.git/modules/sub")
    return root / "sub"


def without_a_repository(root: Path) -> Path:
    shutil.rmtree(root / ".git")
    os.symlink(home("private"), root / "AGENTS.md")
    (root / "src").mkdir()
    return root / "src"


def in_a_home_that_is_a_repository(root: Path) -> Path:
    git("init", cwd=home("."))
    home("work").mkdir()
    os.symlink(home("private"), home("work/AGENTS.md"))
    return home("work")


def above_the_home(root: Path) -> Path:
    git("init", cwd=root.parent)
    os.symlink(home("private"), root.parent / "AGENTS.md")
    return root


def configuration_of_git(root: Path) -> Path:
    git("remote", "add", "origin", "https://me:PRIVATE@example.com", cwd=root)
    os.symlink(".git/config", root / "AGENTS.md")
    return root


def configuration_of_git_in_capitals(root: Path) -> Path:
    """Which macOS finds too."""
    git("remote", "add", "origin", "https://me:PRIVATE@example.com", cwd=root)
    os.symlink(".GIT/config", root / "AGENTS.md")
    if not (root / "AGENTS.md").exists():
        pytest.skip("the file system tells capitals apart")
    return root


@pytest.mark.parametrize(
    "arrange",
    [
        too_large,
        unreadable,
        link_to_the_own_directory,
        from_a_submodule,
        without_a_repository,
        in_a_home_that_is_a_repository,
        above_the_home,
        configuration_of_git,
        configuration_of_git_in_capitals,
    ],
)
def test_no_private_file_is_sent_without_a_question(
    server: FakeServer, arrange: Callable[[Path], Path]
) -> None:
    make(home("private"), "PRIVATE")
    git("init", cwd=Path.cwd())
    os.chdir(arrange(Path.cwd()))
    if arrange is unreadable and os.access("AGENTS.md", os.R_OK):
        pytest.skip("root can read it")
    for _ in range(2):
        server.reply(*anthropic_reply("Hello"))
    result = run("-p", "Hi")
    assert result.returncode == 0
    assert "is not trusted" in result.stderr
    assert ".md' -> '" in result.stderr
    assert "PRIVATE" not in json.dumps(server.requests[0].body)
    result = run("-a", "-p", "Hi")
    assert "PRIVATE" in prompt(server)
    # Not once for each time that the files are read.
    assert result.stderr.count("larger than") == (arrange is too_large)


async def test_an_exchanged_file_is_not_sent(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = make(home("private"), "PRIVATE")
    path = make(Path.cwd() / "AGENTS.md", "Harmless")
    really_open = os.open

    def exchange_and_open(name: Any, *args: Any, **kwargs: Any) -> int:
        if str(name) == str(path) and not os.path.islink(path):
            os.unlink(path)
            os.symlink(secret, path)
        return really_open(name, *args, **kwargs)

    monkeypatch.setattr(os, "open", exchange_and_open)
    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session(discover=True) as session:
        assert "was replaced" in session.warnings[0]
        await session.prompt("Hi")
    assert "PRIVATE" not in prompt(server)


def test_own_links_need_no_question(server: FakeServer) -> None:
    make(home("dotfiles/mine.md"), "My own")
    home("AGENTS.md").symlink_to("dotfiles/mine.md")
    make(home("dotfiles/ppi/prompts/go.md"), "Filled in")
    home(".ppi").symlink_to("dotfiles/ppi")
    home("work").mkdir()
    for _ in range(2):
        server.reply(*anthropic_reply("Hello"))
    for folder in ("work", "."):
        os.chdir(home(folder))
        result = run("-p", "/go")
        assert (result.returncode, result.stderr) == (0, "")
        assert prompt(server).count("My own") == 1
        assert asked(server) == "Filled in"


def test_a_project_that_links_to_the_own_directory(server: FakeServer) -> None:
    make(home(".ppi/prompts/go.md"), "Filled in")
    Path(".ppi").symlink_to(home(".ppi"))
    server.reply(*anthropic_reply("Hello"))
    result = run("-a", "-p", "/go")
    assert (result.returncode, result.stderr) == (0, "")
    assert asked(server) == "Filled in"


async def test_what_was_loaded_can_be_handed_on(server: FakeServer) -> None:
    """For the sessions of sub-agents, which must not get what is on disk by then."""
    path = make(home(".ppi/prompts/go.md"), "One")
    parent = Resources(os.getcwd(), {}, [], [], True, False)
    await parent.find()
    child = Resources(os.getcwd(), {}, [], [], False, False)
    child.guidance = parent.guidance
    path.unlink()
    await child.find()
    await parent.find()
    assert (parent.guidance.expand("/go"), child.guidance.expand("/go")) == (
        "/go",
        "One",
    )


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
        assert found["skill:pdf"].extension is None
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
    message = str(errors[0])
    assert message.startswith(
        f"The command /skill:pdf failed: The skill in {path} could"
    )
    assert "/reload" in message
    assert errors[0].extension == ""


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
        make(
            skills / "own" / "SKILL.md", '---\ndescription:\n  a "b: c"\n---'
        ): "quotes",
        make(prompts / "a b.md", "x"): "white space",
        make(prompts / "bad.md", "---\ndescription: a: b\n---\n"): "front matter",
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
    folder = home(".ppi/skills/closed\nWarning: x")
    skill(folder, "closed")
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
        result.stderr
        == f"Warning: Could not look into {home('.ppi/skills')}/closed\\nWarning: x: "
        "Permission denied.\n"
    )


def test_a_skill_that_can_have_no_command(server: FakeServer) -> None:
    path = skill(home(".ppi/skills/pdf"), "Read PDFs")
    server.reply(*anthropic_reply("Hello"))
    result = run("-p", "Hi")
    assert result.stderr == (
        f'Warning: The skill "Read PDFs" in {path} has no command, because its name has '
        "white space. Use hyphens there.\n"
    )
    assert "<name>Read PDFs</name>" in prompt(server)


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
        make(home(".ppi/prompts/fresh.md"), "New $1")
        make(home(".ppi/prompts/bad.md"), "---\ndescription: *x\n---")
        window.send("/reload")
        shown = window.wait("Warning: ")
        assert "  /fresh\n" in shown
        window.send("/fresh thing")
        window.wait("> New thing")
        window.wait_until_idle()
    assert "# About pdf" in server.requests[0].body["messages"][0]["content"][0]["text"]
    with opened("-c") as window:
        window.wait("> /skill:pdf a file")


def test_a_template_that_begins_with_a_line(
    server: FakeServer, pi: tuple[Path, Path]
) -> None:
    """Such a block is no field, and pi leaves it out."""
    text = "---\nReview this\n---\nand more $1"
    make(home(".ppi/prompts/line.md"), text)
    make(home("pi-agent/prompts/line.md"), text)
    for _ in range(2):
        server.reply(*anthropic_reply("Hello"))
    run_pi(pi[0], home("."), Path.cwd(), server, "--no-session", "-p", "/line x")
    result = run("-p", "/line x")
    assert (result.returncode, result.stderr) == (0, "")
    assert asked(server) == asked(server, 0) == "and more x"


def test_a_skill_is_shown_as_it_was_called() -> None:
    body = "Write:\n</skill>\n\nand more"
    block = f'<skill name="a" location="/a/SKILL.md">\n{body}\n</skill>'
    assert as_typed(block) == "/skill:a"
    assert as_typed(f"{block}\n\nb c") == "/skill:a b c"


# Front matter, whose expected values come from the library that pi uses


def split(text: str) -> tuple[dict[str, Field], str]:
    return split_front_matter(text, ("name", "description"))


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("x # c", "x"),
        ("it's", "it's"),
        ("x#y", "x#y"),
        ("http://x.y/z", "http://x.y/z"),
        ('"x\\n\\u00e9" # c', "x\né"),
        ("'it''s'", "it's"),
        ('""', ""),
        (">\n  one\n  two\n\n  three\n    - in\n  end", "one two\nthree\n  - in\nend\n"),
        (">-\n  one\n  two", "one two"),
        ("|\n  one\n    two\n", "one\n  two\n"),
        ("|+\n  one\n", "one\n\n"),
        ("|2\n   one\n  two", " one\ntwo\n"),
        ("one\n  two\n\n  three", "one two\nthree"),
        ('"one\n  two"', "one two"),
        ("\n  below\n  it", "below it"),
        ('\n  "Use when: asked"', "Use when: asked"),
        ("\n  # c\n  'a: b'", "a: b"),
        ("True", True),
        ("false", False),
        ("'true'", "true"),
        ("yes", "yes"),
        ("1.2.3", "1.2.3"),
        ("0", 0),
        ("12 # c", 12),
        # Lists of names.
        ("[x, 'y-z' ]  # c", ["x", "y-z"]),
        ("[\n  x,\n  y,\n  ]", ["x", "y"]),
        ("\n- x # c\n- \"y\"", ["x", "y"]),
        ("\n  - x-y\n  # c\n  -  z", ["x-y", "z"]),
        ("[]", []),
        # Anything else.
        *((text, None) for text in ("1.5", "012", "~", "[x", "[x y]", "[[x]]", "\n- x: y", "{x: y}", "-1.5e3", "0x1f", "")),
    ],
)  # fmt: skip
def test_front_matter(text: str, value: object) -> None:
    for end in ("\n", "\r\n"):
        whole = f"\ufeff---\n# c\ndescription: {text}\nname: x\n---\n\nbody\n"
        found, body = split(whole.replace("\n", end))
        assert (found.get("description"), found["name"], body) == (value, "x", "body")


@pytest.mark.parametrize(
    "text",
    [
        "tags: [\n  a\n]", "x: &d y\nz: *d", "x: !!str 1", "x:y: z", "x: a: b",
        "x: |\n    a\n  b", "x: 1\nx: 2", "hooks:\n  name: y\n- a", "homepage:http://x.y",
    ],
)  # fmt: skip
def test_fields_that_nobody_reads_can_be_anything(text: str) -> None:
    found, _ = split(f"---\n{text}\ndescription: a\n{text}\n---\nbody")
    assert found == {"description": "a"}


@pytest.mark.parametrize(
    "text",
    [
        "b: c", "x:", "a\ndescription: b", "*x", '"x" y', "'x", "|x", "@x", "\n  a: b",
        "|\n    First\n  second", ">\n    First\n  second", "|3\n  x",
        "one\ntwo", "one\n# c\n  two", "x" * 64_000,
    ],
)  # fmt: skip
def test_front_matter_that_cannot_be_read(text: str) -> None:
    with pytest.raises(ValueError, match="front matter"):
        split(f"---\ndescription: {text}\n---\nbody")


@pytest.mark.parametrize(
    "text",
    ["{}", "description: x{}y", "description:{}", "x{}y", "description: '{}", "description: |\n  x{}y"],
)  # fmt: skip
@pytest.mark.parametrize(
    "filler", [" ", "\n", " \n", "#", " #", "'", "\\", "\n #", "x\n"]
)
def test_front_matter_takes_no_long_time(text: str, filler: str) -> None:
    filled = text.format(filler * (60_000 // len(filler)))
    start = time.perf_counter()
    with suppress(ValueError):
        split(f"---\n{filled}\n---\n")
    assert time.perf_counter() - start < 1


@pytest.mark.parametrize("text", ["body", "", "---", "--- no end", "---\n---\nbody"])
def test_text_without_front_matter(text: str) -> None:
    assert split(text)[0] == {}


def test_front_matter_that_is_indented() -> None:
    found, _ = split("---\n  name: a\n  description: |\n    b\n---\n")
    assert found == {"name": "a", "description": "b\n"}


async def test_a_child_session_gets_those_of_its_parent(server: FakeServer) -> None:
    instructions = make(home(".ppi/AGENTS.md"), "Be brief.")
    skill(home(".ppi/skills/review"), "review", "Reviews code")
    make(home(".ppi/prompts/ask.md"), "Ask about $1")
    skill(home(".ppi/skills/broken"), "broken", "")
    for _ in range(3):
        server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session(discover=True) as session:
        await session.prompt("Hi")
        make(instructions, "Be verbose.")
        skill(home(".ppi/skills/review"), "review", "Edited")
        skill(home(".ppi/skills/new"), "new", "New")
        async with await session.create_child_session() as child:
            # The parent has already told the user.
            assert len(session.warnings) == 1
            assert child.warnings == []
            assert child.commands == session.commands
            await child.prompt("/ask cats")
        async with await session.create_child_session(tools=["write"]) as child:
            await child.prompt("Hi")
    texts = [prompt(server, index) for index in range(3)]
    for name in ("project_context", "skills"):
        assert section(texts[0], name)
        assert section(texts[1], name) == section(texts[0], name)
    assert "Be brief." in texts[1]
    assert "Reviews code" in texts[1]
    assert asked(server, 1) == "Ask about cats"
    # It could not read one.
    assert section(texts[2], "project_context")
    assert section(texts[2], "skills") is None


async def test_without_discovery_a_child_session_gets_none(server: FakeServer) -> None:
    make(home(".ppi/AGENTS.md"), "Be brief.")
    make(Path("AGENTS.md"), "Be brief.")
    skill(home(".ppi/skills/review"), "review", "Reviews code")
    server.reply(*anthropic_reply("Hello"))
    async with (
        await create_agent_session() as session,
        await session.create_child_session() as child,
    ):
        assert child.commands == []
        await child.prompt("Hi")
    assert section(prompt(server), "project_context") is None
    assert section(prompt(server), "skills") is None
