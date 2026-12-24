"""Installing from an index and from git, and listing, updating and removing packages."""

import json
import os
import shutil
import signal
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply, anthropic_tools
from test_cli import PPI, run
from test_packages import (
    ENTRY,
    TOOL,
    UV,
    cache,
    installed,
    launch,
    make_package,
    offline,
    ppi_home,
    settings,
    snapshot,
    use,
    wait_for,
    wheels,
)
from wheels import agent_wheel, simple_wheel

from ppi import PpiError, create_agent_session, find_packages

__all__ = ["cache", "offline", "ppi_home", "wheels"]

pytestmark = pytest.mark.timeout(180)

SKILL = "---\nname: {name}\ndescription: How to {name}\n---\nBe kind.\n"
GUIDANCE = """
[project.entry-points."ppi.skills"]
{name} = "{name}.skills"
[project.entry-points."ppi.prompts"]
{name} = "{name}.prompts"
"""


def manage(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [PPI, *args], check=False, capture_output=True, text=True, timeout=120
    )


def done(*args: str | Path) -> str:
    result = manage(*args)
    assert result.returncode == 0, result.stderr
    return result.stdout


def refused(*args: str | Path) -> str:
    result = manage(*args)
    assert (result.returncode, result.stdout) == (1, "")
    assert "Traceback" not in result.stderr
    return result.stderr


@pytest.fixture
def index(tmp_path: Path, wheels: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """What only this test can install."""
    folder = tmp_path / "index"
    folder.mkdir()
    monkeypatch.setenv("UV_FIND_LINKS", f"{wheels},{folder}")
    return folder


def publish(index: Path, name: str, version: str, needs: str = "") -> None:
    """A release with a tool that returns its version."""
    code = TOOL.format(name=name, answer=f"{name} {version}")
    entry = f"[ppi.extensions]\n{name} = {name}:extension\n"
    simple_wheel(index, name, version, code, entry, needs)


def commit(folder: Path) -> str:
    """Commit all files, and return the hash."""
    who = ("-c", "user.name=a", "-c", "user.email=a@example.com")
    git = ["git", "-C", str(folder), *who, "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "Change"], check=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True)
    return head.stdout.decode().strip()


def make_guide(path: Path, name: str = "guide") -> Path:
    """A package without an extension. Importing it would fail."""
    make_package(
        path,
        name,
        code="raise SystemExit('imported')",
        entry=GUIDANCE.format(name=name),
    )
    module = path / "src" / name
    (module / "skills" / "greet").mkdir(parents=True)
    (module / "skills" / "greet" / "SKILL.md").write_text(
        SKILL.format(name="greet"), "utf-8"
    )
    (module / "prompts").mkdir()
    (module / "prompts" / "hello.md").write_text("Say hello to $1.", "utf-8")
    return path


def environments(ppi_home: Path) -> list[str]:
    return sorted(path.name for path in (ppi_home / "packages").glob("env-*"))


def test_a_package_from_an_index(
    server: FakeServer, index: Path, ppi_home: Path
) -> None:
    assert done("list") == "No packages are installed.\n"
    publish(index, "one", "1.0")
    publish(index, "two", "1.0")
    output = done("install", "pypi:one")
    assert "Installed pypi:one (one 1.0) with: one." in output
    assert "Restart ppi" in output
    assert stat.S_IMODE((ppi_home / "settings.json").stat().st_mode) == 0o600

    # Another change does not move a package that it is not about.
    publish(index, "one", "2.0")
    done("install", "pypi:Two==1.0")
    publish(index, "two", "2.0")
    assert done("list") == "pypi:one\n  one 1.0: one\npypi:Two==1.0\n  two 1.0: two\n"
    assert use(server, "one") == "one 1.0"

    output = done("update")
    assert "Updated to one 2.0." in output
    assert "Restart ppi" in output
    assert use(server, "one") == "one 2.0"
    assert use(server, "two") == "two 1.0"
    assert "No package has a newer version" in done("update", "pypi:one")

    # A given version is part of the entry, so the entry has to change.
    assert "ppi install 'pypi:two>=1'" in refused("update", "pypi:two>=1")
    assert "two 2.0" in done("install", "pypi:two")
    assert settings(ppi_home) == {"packages": ["pypi:one", "pypi:two"]}

    output = done("remove", "pypi:one==1.0")
    assert "Restart ppi" in output
    assert done("list") == "pypi:two\n  two 2.0: two\n"
    assert "not installed" in refused("remove", "pypi:one")


def test_a_package_from_git(server: FakeServer, tmp_path: Path, ppi_home: Path) -> None:
    repository = make_package(tmp_path / "repo", answer="old")
    first = commit(repository)
    source = f"git:file://{repository}@main"
    assert f"(words 1.0 ({first[:10]}))" in done("install", source)
    assert settings(ppi_home) == {"packages": [source]}
    assert use(server, "words") == "old"

    make_package(repository, answer="newer")
    second = commit(repository)
    installed(make_package(tmp_path / "one", "one"))
    assert first[:10] in done("list")
    assert use(server, "words") == "old"
    assert f"Updated to words 1.0 ({second[:10]})." in done("update", source)
    assert use(server, "words") == "newer"

    # Another version of the same package takes its place.
    done("install", f"git:file://{repository}@{first}")
    assert settings(ppi_home)["packages"][0].endswith(first)
    assert use(server, "words") == "old"
    done("remove", f"git:file://{repository}")
    assert settings(ppi_home) == {"packages": ["../../one"]}
    assert "couldn't find remote ref" in refused("install", f"{source}x")


@pytest.mark.parametrize("from_git", [False, True])
def test_a_package_with_only_skills_and_prompt_templates(
    server: FakeServer, tmp_path: Path, ppi_home: Path, from_git: bool
) -> None:
    package = make_guide(tmp_path / "guide")
    source = str(package)
    if from_git:
        commit(package)
        source = f"git:file://{package}"
    assert "with: prompt templates, skills." in done("install", source)

    server.reply(*anthropic_reply("Hello"))
    result = run("-p", "/hello Ann")
    assert (result.returncode, result.stderr) == (0, "")
    body = server.requests[-1].body
    assert body["messages"][-1]["content"][-1]["text"] == "Say hello to Ann."
    system = json.dumps(body["system"])
    assert "How to greet" in system
    folder = ppi_home / "packages" if from_git else package
    assert f"<location>{folder}" in system
    assert "guide/skills/greet/SKILL.md</location>" in system

    # What the user has written wins.
    own = ppi_home / "prompts" / "hello.md"
    own.parent.mkdir()
    own.write_text("Mine", "utf-8")
    server.reply(*anthropic_reply("Hello"))
    result = run("-p", "/hello Ann")
    assert "has the same name" in result.stderr
    assert server.requests[-1].body["messages"][-1]["content"][-1]["text"] == "Mine"


@pytest.mark.parametrize("value", ["guide.missing", "missing.skills", "guide"])
def test_skills_that_are_not_in_the_package(tmp_path: Path, value: str) -> None:
    entry = f'[project.entry-points."ppi.skills"]\nguide = "{value}"'
    package = make_package(tmp_path / "guide", "guide", entry=entry)
    assert f'no directory "{value}" with Markdown files' in refused("install", package)


def test_a_conflict_names_the_packages(
    server: FakeServer, tmp_path: Path, index: Path, ppi_home: Path
) -> None:
    publish(index, "old", "1.0", "greeting<2")
    publish(index, "other", "1.0")
    done("install", "pypi:other")
    done("install", "pypi:old")
    before = (ppi_home / "settings.json").read_bytes(), environments(ppi_home)
    new = make_package(tmp_path / "new", "new", needs='"greeting>=2"')
    errors = refused("install", new)
    assert errors.endswith(
        f"These cannot be installed together:\n  pypi:old\n  {new}\n"
        "  old needs greeting<2\n  new needs greeting>=2\n"
        "Nothing was changed.\n"
    )
    assert ((ppi_home / "settings.json").read_bytes(), environments(ppi_home)) == before
    assert use(server, "old") == "old 1.0"

    alone = make_package(tmp_path / "alone", "alone", needs='"pydantic<2"')
    errors = refused("install", alone)
    assert f"\n  {alone}\n  ppi itself (ppi-agent " in errors
    assert "pypi:" not in errors
    assert "pypi:missing cannot be installed" in refused("install", "pypi:missing")


def test_an_update_of_ppi_that_does_not_fit_the_packages(
    server: FakeServer, tmp_path: Path, wheels: Path, ppi_home: Path
) -> None:
    names = ["one", "two", "three"]
    needs = {"one": '"greeting<2"', "two": '"greeting<1.5"', "three": ""}
    paths = [make_package(tmp_path / name, name, needs=needs[name]) for name in names]
    for path in paths:
        installed(path)
    release = tmp_path / "release"
    subprocess.run([UV, "venv", "-q", "-p", sys.executable, release], check=True)
    wheel = agent_wheel(tmp_path, "0.1.1", needs="greeting>=2")
    into = [UV, "pip", "install", "-q", "-p", release / "bin" / "python"]
    subprocess.run([*into, wheel], check=True)

    def new_ppi(*args: str | Path) -> subprocess.CompletedProcess[str]:
        command = [release / "bin" / "ppi", *args]
        return subprocess.run(command, check=False, capture_output=True, text=True)

    result = new_ppi("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert "ppi was updated" in result.stderr
    assert "ppi itself (ppi-agent 0.1.1)" in result.stderr
    assert f"  ppi remove {paths[0]}\n" in result.stderr
    assert "They are not ready" in new_ppi("list").stderr
    # One after the other, although the rest does not work yet after the first.
    result = new_ppi("remove", paths[0])
    assert result.returncode == 0, result.stderr
    assert "do not work yet" in result.stderr
    result = new_ppi("remove", paths[1])
    assert result.returncode == 0, result.stderr
    assert "do not work yet" not in result.stderr
    assert use(server, "three", release / "bin" / "ppi") == "from three"


def test_the_last_package_goes_without_an_index(
    server: FakeServer, tmp_path: Path, ppi_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = make_package(tmp_path / "words")
    installed(package)
    shutil.rmtree(package)
    monkeypatch.delenv("UV_FIND_LINKS")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "empty"))
    assert "Removed" in done("remove", "../words")
    assert settings(ppi_home) == {"packages": []}
    assert [path.name for path in (ppi_home / "packages").iterdir()] == ["lock"]
    server.reply(*anthropic_reply("Hello"))
    assert run("-p", "Hi").stdout == "Hello\n"
    assert "No packages are installed" in refused("update")


def test_a_running_session_keeps_its_environment(
    server: FakeServer, tmp_path: Path, ppi_home: Path
) -> None:
    repository = make_guide(tmp_path / "guide")
    commit(repository)
    done("install", f"git:file://{repository}")
    [old] = environments(ppi_home)
    barrier = Barrier()
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    with subprocess.Popen(
        [PPI, "-p", "Hi"], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as process:
        assert process.stdout
        assert os.read(process.stdout.fileno(), 100) == b"Hel"
        shutil.rmtree(repository / "src" / "guide" / "skills")
        entry = '[project.entry-points."ppi.prompts"]\nguide = "guide.prompts"'
        make_package(repository, "guide", code="", entry=entry)
        commit(repository)
        # What was never finished is deleted, unlike what is in use.
        (ppi_home / "packages" / "env-killed" / "lib").mkdir(parents=True)
        done("update")
        assert "env-killed" not in environments(ppi_home)
        assert old in environments(ppi_home)
        assert len(environments(ppi_home)) == 2
        system = json.dumps(server.requests[-1].body["system"])
        location = system.partition("<location>")[2].partition("</location>")[0]
        assert Path(location).read_text("utf-8").endswith("Be kind.\n")
        barrier.release()
        assert process.communicate()[0] == b"lo\n"
    done("update")
    assert old not in environments(ppi_home)
    assert len(environments(ppi_home)) == 1


def test_a_child_session_after_its_packages_are_gone(
    server: FakeServer, tmp_path: Path, ppi_home: Path
) -> None:
    """The model delegates after another process has updated and removed the package."""
    code = """
def extension(pi):
    @pi.on("tool_call")
    def gate(event, ctx):
        if event["toolName"] == "bash":
            return {"block": True, "reason": "The gate"}

    @pi.register_tool
    async def delegate() -> str:
        "Hand over."
        async with await pi.create_child_session() as child:
            await child.prompt("/hello Ann")
            return "Handed over"
"""
    repository = make_guide(tmp_path / "guide")
    entry = f'{ENTRY}gate = "guide:extension"\n' + GUIDANCE.format(name="guide")
    make_package(repository, "guide", code=code, entry=entry)
    commit(repository)
    done("install", f"git:file://{repository}")
    [old] = environments(ppi_home)
    barrier = Barrier()
    server.reply(barrier, *anthropic_tools(("delegate", {})))
    with subprocess.Popen(
        [PPI, "-p", "Go"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    ) as process:
        wait_for(lambda: bool(server.requests))
        make_package(repository, "guide", code="def extension(pi): ...", entry=entry)
        commit(repository)
        done("update")
        done("remove", f"git:file://{repository}")
        assert environments(ppi_home) == [old]
        system = json.dumps(server.requests[0].body["system"])
        skill = system.partition("<location>")[2].partition("</location>")[0]
        assert old in skill
        calls = ("bash", {"command": "touch made"}), ("read", {"path": skill})
        server.reply(*anthropic_tools(*calls))
        server.reply(*anthropic_reply("Child is done"))
        server.reply(*anthropic_reply("Done"))
        barrier.release()
        output, errors = process.communicate(timeout=60)
    assert (process.returncode, output) == (0, "Done\n"), errors
    child = server.requests[1].body
    assert "How to greet" in json.dumps(child["system"])
    assert "Say hello to Ann." in json.dumps(child["messages"])
    results = json.dumps(server.requests[2].body["messages"][-1])
    assert "The gate" in results
    assert "Be kind." in results
    assert not (tmp_path / "project" / "made").exists()


def test_killed_between_the_environment_and_the_settings(
    server: FakeServer, tmp_path: Path, ppi_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed(make_package(tmp_path / "one", "one"))
    kill = """
import os
replace = os.replace
def fail(source, target):
    if os.path.basename(target) == "settings.json":
        os.kill(os.getpid(), 9)
    replace(source, target)
os.replace = fail
"""
    result = launch(kill, "install", str(make_package(tmp_path / "two", "two")))
    assert result.returncode == -signal.SIGKILL
    assert settings(ppi_home) == {"packages": ["../../one"]}
    # The old environment is still there, so nothing has to be downloaded.
    monkeypatch.delenv("UV_FIND_LINKS")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "empty"))
    assert use(server, "one") == "from one"
    monkeypatch.undo()


@pytest.mark.parametrize(
    "source",
    [
        *(
            "pypi:",
            "pypi:-e",
            "pypi:a b",
            "pypi:one@1.0",
            "pypi:one==1.0;x",
            "pypi:one,",
        ),
        *("pypi:one @ file:///x", "pypi:one==$HOME", "pypi:../one", "npm:one"),
        *("git:", "git:--upload-pack=x", "git:-c/x", "git:ssh://-oProxyCommand=x/y"),
        *("git:https://example.com/a@--upload-pack=x", "git:ext::sh -c x"),
        *("git:https://example.com/a b", "git:https://example.com/${HOME}"),
        *("git:https://example.com/a#egg=b", "git:https://example.com/a\nb"),
    ],
)
def test_a_source_cannot_be_an_option_or_anything_else(
    ppi_home: Path, source: str
) -> None:
    refused("install", source)
    assert not (ppi_home / "settings.json").exists()
    assert "Write it as" in refused("install", source) or source == "npm:one"


@pytest.mark.parametrize(
    "source",
    [
        "git:https://ann:s3cret@example.com/a",
        "git:https://s3cret@example.com/a",
        "git:ssh://git:s3cret@example.com/a",
        "https://ann:s3cret@example.com/a",
    ],
)
def test_a_password_is_neither_shown_nor_saved(ppi_home: Path, source: str) -> None:
    assert "s3cret" not in refused("install", source)
    assert not (ppi_home / "settings.json").exists()
    ppi_home.mkdir(exist_ok=True)
    (ppi_home / "settings.json").write_text(json.dumps({"packages": [source]}), "utf-8")
    assert "s3cret" not in refused("-p", "Hi")


def test_the_password_of_an_index_is_not_shown(
    ppi_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("UV_OFFLINE")
    monkeypatch.delenv("UV_NO_INDEX")
    monkeypatch.setenv("UV_HTTP_RETRIES", "0")
    monkeypatch.setenv("UV_DEFAULT_INDEX", "http://ann:s3cret@127.0.0.1:9/simple")
    errors = refused("install", "pypi:one")
    assert "127.0.0.1:9" in errors
    assert "s3cret" not in errors
    assert "Nothing was changed" in errors


def test_a_package_cannot_control_the_terminal(tmp_path: Path) -> None:
    code = (
        "import sys\nsys.stderr.write('\\x1b]0;a\\x07')\nraise ValueError('\\x1b[2Jb')"
    )
    errors = refused("install", make_package(tmp_path / "bad", "bad", code=code))
    assert "ValueError: ?[2Jb" in errors
    assert not {"\x1b", "\x07"} & set(errors)


@pytest.mark.parametrize(
    "code",
    [
        "import time\ntime.sleep(60)",
        # It ends, but leaves something behind that holds the pipe open.
        "import subprocess\nsubprocess.Popen(['sleep', '60'])\nimport missing_module",
    ],
)
def test_a_package_that_hangs(tmp_path: Path, ppi_home: Path, code: str) -> None:
    package = make_package(tmp_path / "slow", "slow", code=code)
    hurry = "import ppi_launcher._install as install\ninstall.CHECK_SECONDS = 3"
    result = launch(hurry, "install", str(package))
    assert result.returncode == 1
    assert f"Checking {package}" in result.stderr
    assert ("longer than 3 seconds" in result.stderr) == ("time" in code)
    assert environments(ppi_home) == []


def test_two_sources_of_one_package(tmp_path: Path, index: Path) -> None:
    publish(index, "words", "1.0")
    done("install", "pypi:words")
    package = make_package(tmp_path / "words")
    assert "pypi:words" in (errors := refused("install", package))
    assert str(package) in errors


def test_a_failed_removal_changes_nothing(tmp_path: Path, ppi_home: Path) -> None:
    one = make_package(tmp_path / "one", "one")
    two = make_package(tmp_path / "two", "two")
    installed(one)
    installed(two)
    # Only another change notices this.
    make_package(two, "two", needs='"missing"')
    before = snapshot(ppi_home)
    errors = refused("remove", one)
    assert f"{two} cannot be installed" in errors
    assert "Nothing was changed" in errors
    assert snapshot(ppi_home) == before


async def test_the_sdk_uses_packages_of_its_own_environment(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert find_packages() == []
    code = "def extension(pi): pi.register_command('say')(print)"
    entry = ENTRY.replace("project.entry-points.", "").replace('"', "")
    make_guide(tmp_path / "guide")
    shutil.copytree(tmp_path / "guide" / "src", tmp_path / "site")
    guidance = GUIDANCE.format(name="guide").replace("project.entry-points.", "")
    for name, declared in (
        ("guide", guidance.replace('"', "")),
        ("words", f"{entry}words = words:extension\n"),
        ("library", ""),
    ):
        info = tmp_path / "site" / f"{name}-1.0.dist-info"
        info.mkdir()
        metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n"
        (info / "METADATA").write_text(metadata, "utf-8")
        (info / "entry_points.txt").write_text(declared, "utf-8")
    (tmp_path / "site" / "words.py").write_text(code, "utf-8")
    monkeypatch.syspath_prepend(tmp_path / "site")

    assert find_packages() == ["guide", "words"]
    async with await create_agent_session(packages=find_packages()) as session:
        names = [command.name for command in session.commands]
        assert names == ["say", "skill:greet", "hello"]
    async with await create_agent_session(packages=["guide"]) as session:
        assert [one.name for one in session.commands] == ["skill:greet", "hello"]
        server.reply(*anthropic_reply("Hello"))
        await session.prompt("Hi")
        assert "How to greet" in json.dumps(server.requests[-1].body["system"])
        # Its files are read again.
        (tmp_path / "site" / "guide" / "prompts" / "hello.md").unlink()
        shutil.rmtree(tmp_path / "site" / "guide" / "skills")
        await session.reload()
        assert session.commands == []
        assert "guide.skills" in session.warnings[0]
    async with await create_agent_session() as session:
        assert session.commands == []
    for name in ("missing", "library"):
        with pytest.raises(PpiError, match=f"'{name}'"):
            await create_agent_session(packages=[name])
    with pytest.raises(TypeError, match="list of names"):
        await create_agent_session(packages="guide")
