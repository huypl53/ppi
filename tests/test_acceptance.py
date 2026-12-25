"""What v1 needs and no other test shows: installing, the sample package, and the real pi."""

import json
import os
import shutil
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, anthropic_reply, anthropic_tools
from real_pi import run_pi
from test_builtin import SHIPPED, entries, put, tool_names
from test_cli import run
from test_guides import ROOT, examples, git, shell
from test_interactive import opened
from test_manage_packages import commit, done, environments, index, publish
from test_packages import UV, cache, make_package, offline, ppi_home, settings, wheels
from test_resume import conversation
from wheels import put_package, wheel_again

__all__ = ["cache", "index", "offline", "ppi_home", "wheels"]

pytestmark = pytest.mark.timeout(180)

SAMPLE = ROOT / "examples" / "ppi-dependency-check"
PYPROJECT = '[project]\nname = "mine"\nversion = "1"\ndependencies = ["httpx>=2"]\n'
MISFIT = "These dependencies do not fit:\nhttpx>=2: 1.0 is installed"
UNCHECKED = "Nothing was checked: pyproject.toml has no static project.dependencies."


def environment_with_httpx(about: str = "version_info = 3.12.12") -> Path:
    """`about` is a line of pyvenv.cfg, by default as uv writes it."""
    put(".venv/pyvenv.cfg", f"home = /usr/bin\n{about}\nprompt = mine\n")
    return put_package(Path(".venv/lib/python3.12/site-packages"), "httpx", {}, "")


def test_from_installation_to_the_first_answer(
    server: FakeServer, tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As a user without Python, a checkout or anything of ours."""
    checkout = tmp_path / "checkout"
    shutil.copytree(
        ROOT / "src", checkout / "src", ignore=shutil.ignore_patterns("__pycache__")
    )
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy(ROOT / name, checkout)
    monkeypatch.setenv("UV_PYTHON", sys.executable)
    subprocess.run([UV, "build", "-q", "--wheel", "-o", index, checkout], check=True)
    for name in [name for name in os.environ if name.startswith("XDG_")]:
        monkeypatch.delenv(name)
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("uv", "uvx"):
        (tools / name).symlink_to(UV.with_name(name))
    path = f"{tmp_path / 'home' / '.local' / 'bin'}:{tools}:/usr/bin:/bin"

    server.reply(*anthropic_reply("None"))
    result = shell(examples("README.md", "sh")[0], path)
    assert (result.returncode, result.stdout) == (0, "None\n"), result.stderr
    assert server.requests[0].headers["x-api-key"] == "your-key"

    # The help that the guide on extensions names.
    result = shell(examples("docs/extensions.md", "sh")[1], path)
    assert result.returncode == 0, result.stderr
    for word in (
        "register_tool",
        "Let the model call a function",
        "before_agent_start",
    ):
        assert word in result.stdout


def test_the_guide_shows_the_sample_package() -> None:
    (config,) = examples("docs/packages.md", "toml")
    assert config == (SAMPLE / "pyproject.toml").read_text("utf-8")
    _, tree = examples("docs/packages.md", "text")
    names = {line.split("── ")[-1].strip("/ \n") for line in tree.splitlines()}
    assert names == {
        *("ppi-dependency-check", "pyproject.toml", "src/ppi_dependency_check"),
        *("__init__.py", "prompts/upgrade.md", "skills/add-dependency/SKILL.md"),
    }
    module = SAMPLE / "src" / "ppi_dependency_check"
    assert all(
        (SAMPLE / name).exists() or (module / name).exists() or name == SAMPLE.name
        for name in names
    )


def test_the_sample_package(
    server: FakeServer,
    tmp_path: Path,
    index: Path,
    ppi_home: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wheel_again(index, distribution("packaging"))
    repository = tmp_path / "repository"
    shutil.copytree(
        SAMPLE,
        repository / "examples" / SAMPLE.name,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    commit(repository)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.file://{repository}.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "https://github.com/huypl53/ppi")
    put("pyproject.toml", PYPROJECT)
    environment_with_httpx()

    server.reply(*anthropic_reply("Hello"))
    assert run("--no-session", "-p", "Hi").returncode == 0
    before = server.requests.pop().raw

    result = shell(examples("docs/packages.md", "sh")[0])
    assert result.returncode == 0, result.stderr
    assert "all the rights of your user account" in result.stderr
    assert "dependency-check, prompt templates, skills" in result.stdout
    (environment,) = (ppi_home / "packages").glob("env-*")
    assert list(environment.glob("lib/python*/site-packages/packaging"))

    # The command, and the prompt template, whose agent uses the rest.
    server.reply(*anthropic_tools(("check_dependencies", {})))
    text = PYPROJECT.replace("=2", "=1")
    change = ("write", {"path": "./pyproject.toml", "content": text})
    other = ("write", {"path": "other.toml", "content": text})
    server.reply(*anthropic_tools(change, other, first_id=1))
    server.reply(*anthropic_reply("Upgraded"))
    command, template = examples("docs/packages.md", "text")[0].splitlines()
    answered = run("--no-session", "-p", command)
    assert (answered.stdout, answered.stderr) == ("", f"{MISFIT}\n")
    with opened() as window:
        window.send(command)
        window.wait(MISFIT)
        window.send(template)
        window.wait("Upgraded")
        # In lines of their own, as the model gets them.
        assert "\n  All dependencies fit (1).\n" in window.text
        window.wait_until_idle()
        window.send("/quit")
        assert window.leave() == 0
    with opened("-c") as window:
        window.wait("Upgraded")
        assert "\n  All dependencies fit (1).\n" in window.text
    first, second, third = (request.body for request in server.requests)
    asked = first["messages"][-1]["content"][-1]["text"]
    assert asked.startswith("Upgrade the dependency httpx to the newest version.")
    assert "How to add, upgrade or remove a dependency" in json.dumps(first["system"])
    (checked,) = second["messages"][-1]["content"]
    assert checked["content"] == MISFIT
    changed, untouched = third["messages"][-1]["content"]
    assert "All dependencies fit (1)." in json.dumps(changed["content"])
    assert "fit" not in json.dumps(untouched["content"])
    (session,) = (ppi_home / "sessions").rglob("*.jsonl")
    audit = [e["data"] for e in entries(session) if e.get("customType") == "ppi.audit"]
    assert [entry["kind"] for entry in audit] == [
        *("extensions_loaded", "tool_result_patched")
    ]
    assert audit[1]["toolCallId"] == "toolu_1"

    # Gone without a trace.
    put("pyproject.toml", PYPROJECT)
    assert "Removed" in done("remove", f"./ppi/examples/{SAMPLE.name}")
    assert settings(ppi_home) == {"packages": []}
    assert environments(ppi_home) == []
    server.reply(*anthropic_reply("Hello"))
    assert run("--no-session", "-p", "Hi").returncode == 0
    assert server.requests[-1].raw == before


@pytest.mark.parametrize(
    ("pyproject", "result"),
    [
        (
            'dependencies = ["HTTPX", "x; python_version < \'3.12\'"]',
            "All dependencies fit (1).",
        ),
        ('dependencies = ["missing-one>1"]', "missing-one>1: not installed"),
        ("dependencies = []", "All dependencies fit (0)."),
        ("[tool.poetry.dependencies]\nhttpx = '>=2'", UNCHECKED),
        ("dynamic = ['dependencies']", UNCHECKED),
        ('dependencies = ["=1"]', "Expected"),
        ("dependencies = [", "Invalid value"),
    ],
)
async def test_what_the_sample_package_says(
    server: FakeServer, pyproject: str, result: str
) -> None:
    environment_with_httpx()
    text = f"[project]\nname = 'mine'\n{pyproject}\n"
    server.reply(
        *anthropic_tools(("write", {"path": "pyproject.toml", "content": text}))
    )
    server.reply(*anthropic_reply("Done"))
    extension = SAMPLE / "src" / "ppi_dependency_check" / "__init__.py"
    assert run("-e", str(extension), "-p", "Go").returncode == 0
    (written,) = server.requests[1].body["messages"][-1]["content"]
    assert not written["is_error"]
    assert result in json.dumps(written["content"])


@pytest.mark.parametrize("about", ["version_info = 3.12.12", "version = 3.12.12"])
def test_the_sample_package_uses_the_python_of_the_project(
    server: FakeServer, about: str
) -> None:
    """As `uv venv` and as `python -m venv` tell it."""
    site = environment_with_httpx(about)
    # As an interrupted installation leaves it.
    (site / "broken-1.0.dist-info").mkdir()
    needs = [
        "a; python_full_version < '3.12.13'",
        "b; python_full_version < '3.12.12'",
        "c; python_version == '3.12'",
        "broken",
    ]
    put("pyproject.toml", f"[project]\ndependencies = {needs}\n")
    assert checked(server) == (
        "These dependencies do not fit:\n"
        'a; python_full_version < "3.12.13": not installed\n'
        'c; python_version == "3.12": not installed\n'
        "broken: not installed"
    )


def test_the_sample_package_without_anything_to_check(server: FakeServer) -> None:
    assert checked(server) == f"There is no pyproject.toml in {Path.cwd()}."
    put("pyproject.toml", PYPROJECT)
    missing = f"There is no virtual environment in {Path.cwd()}/.venv."
    assert checked(server) == missing
    environment_with_httpx("version = unknown")
    assert "does not tell the version of Python" in checked(server)


def checked(server: FakeServer) -> str:
    """What the model gets from the tool."""
    server.reply(*anthropic_tools(("check_dependencies", {})))
    server.reply(*anthropic_reply("Done"))
    extension = SAMPLE / "src" / "ppi_dependency_check" / "__init__.py"
    assert run("-e", str(extension), "-p", "Go").returncode == 0
    (result,) = server.requests[-1].body["messages"][-1]["content"]
    return result["content"]


def test_the_other_commands_of_the_guide(
    tmp_path: Path, index: Path, ppi_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    publish(index, "my_package", "1.2.0")
    package = make_package(tmp_path / "another", "another")
    commit(package)
    git("-C", str(package), "tag", "v1")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", f"url.file://{tmp_path}/.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "https://github.com/me/")
    result = shell(examples("docs/packages.md", "sh")[1])
    assert result.returncode == 0, result.stderr
    assert "Installed pypi:my-package (my_package 1.2.0)" in result.stdout
    assert settings(ppi_home) == {"packages": ["git:https://github.com/me/another@v1"]}


def test_built_in_extensions_that_are_off_leave_no_trace(server: FakeServer) -> None:
    names = [path.stem for path in SHIPPED.glob("[!_]*.py")]
    assert sorted(names) == ["loop_guard", "subagent", "todo"]
    code = (
        "import sys\n"
        "def extension(pi):\n"
        "    pi.on('agent_end')(lambda *_: print("
        "[name for name in sys.modules if '_builtin.' in name], file=sys.stderr))\n"
    )
    put("spy.py", code)
    server.reply(*anthropic_reply("Hello"))
    result = run("-e", "spy.py", "-p", "Hi")
    assert (result.returncode, result.stderr) == (0, "[]\n")
    assert tool_names(server) == ["read", "bash", "edit", "write"]
    (session,) = (Path.home() / ".ppi" / "sessions").rglob("*.jsonl")
    for text in (server.requests[0].raw, session.read_bytes()):
        assert not any(name.encode() in text.lower() for name in (*names, "sub-agent"))


# The real pi


def test_pi_goes_on_with_sessions_of_extensions(
    server: FakeServer, tmp_path: Path, index: Path, pi: tuple[Path, Path]
) -> None:
    """Of `todo`, with a reminder, of `subagent`, of the sub-agent, and of a package."""

    def todo(status: str) -> tuple[str, dict[str, Any]]:
        return "todo", {"todos": [{"text": "Look around", "status": status}]}

    wheel_again(index, distribution("packaging"))
    done("install", shutil.copytree(SAMPLE, tmp_path / "sample"))
    put("pyproject.toml", PYPROJECT)
    environment_with_httpx()
    task = ("subagent", {"agent": "general", "task": "Find main"})
    check = ("check_dependencies", {})
    replies = [
        anthropic_tools(todo("in_progress"), task, check),
        anthropic_reply("I stop"),
        anthropic_tools(todo("done"), first_id=3),
        anthropic_reply("Finished"),
    ]
    for reply in replies:
        server.reply(*reply, to="Go")
    server.reply(*anthropic_reply("In main.py"), to="Find main")
    result = run("-e", "builtin:todo", "-e", "builtin:subagent", "-p", "Go")
    assert (result.returncode, result.stdout) == (0, "I stop\nFinished\n")

    sessions = Path.home() / ".ppi" / "sessions"
    (parent,) = sessions.glob("*/*.jsonl")
    (child,) = sessions.glob("*/*/*.jsonl")
    # All that ppi sent, with the last answer, and nothing of the audit.
    assert "You stopped" in str(conversation(server)) and len(server.requests) == 5
    ours = {
        parent: [*conversation(server), ("assistant", "Finished")],
        child: [*conversation(server, 1), ("assistant", "In main.py")],
    }
    assert ours[child][0] == ("user", "Find main")
    for path, turns in ours.items():
        copy = tmp_path / path.name
        shutil.copy(path, copy)
        before = path.read_bytes()
        server.reply(*anthropic_reply("Welcome"))
        args = (*pi, tmp_path / "project", server, "--session", str(copy))
        assert run_pi(*args, "-p", "Pi here") == "Welcome\n"
        assert copy.read_bytes().startswith(before)
        assert path.read_bytes() == before
        assert entries(copy)[-1]["message"]["content"][0]["text"] == "Welcome"
        theirs = [turn for turn in conversation(server) if turn[0] != "system"]
        assert theirs == [*turns, ("user", "Pi here")]
