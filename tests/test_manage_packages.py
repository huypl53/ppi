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
from wheels import agent_wheel, put_package, simple_wheel, write_wheel

from ppi import PpiError, create_agent_session, find_packages
from ppi_launcher._files import hidden_code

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
    # It does not say that it needs the other one.
    make_package(two, "two", code="import one\ndef extension(pi): ...")
    assert done("install", two)
    before = snapshot(ppi_home)
    errors = refused("remove", one)
    assert "No module named 'one'" in errors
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


def make_wheel(index: Path, name: str, files: dict[str, str], entries: str) -> None:
    info = f"{name}-1.0.dist-info"
    declared = {
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n",
        f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{info}/entry_points.txt": entries,
    }
    data = {file: text.encode() for file, text in {**files, **declared}.items()}
    write_wheel(index, f"{name}-1.0", "py3-none-any", data)


def test_a_package_cannot_replace_the_code_of_another_one(
    server: FakeServer, tmp_path: Path, index: Path, ppi_home: Path
) -> None:
    entry = "[ppi.extensions]\n{0} = extension:extension\n"
    for name in ("gate", "other"):
        code = TOOL.format(name=name, answer=name)
        make_wheel(index, name, {"extension.py": code}, entry.format(name))
    done("install", "pypi:gate")
    before = snapshot(ppi_home)
    errors = refused("install", "pypi:other")
    assert "gate and other cannot be installed together" in errors
    assert "the file extension.py" in errors
    # Nothing was imported.
    assert "Checking" not in errors
    assert snapshot(ppi_home) == before
    assert use(server, "gate") == "gate"

    # The files of a working copy are not listed.
    code = "def extension(pi): ..."
    copies = []
    for name in ("one", "two"):
        copy = make_package(tmp_path / name, name, code=code)
        (copy / "src" / "extension.py").write_text(code, "utf-8")
        copies.append(copy)
        # Python looks into it only after what is installed.
        errors = refused("install", copy)
        assert f"gate and {name} cannot be installed together" in errors
        assert f"extension.py and {copy}/src/extension.py" in errors
    done("remove", "pypi:gate")
    done("install", copies[0])
    errors = refused("install", copies[1])
    assert "one and two cannot be installed together" in errors
    assert f"{copies[0]}/src/extension.py and {copies[1]}/src/extension.py" in errors


@pytest.mark.parametrize("is_release", [True, False])
def test_a_package_cannot_replace_the_agent(
    server: FakeServer, tmp_path: Path, index: Path, ppi_home: Path, is_release: bool
) -> None:
    code = {"ppi/__init__.py": "", "ppi/cli.py": "def main(): return 0"}
    make_wheel(index, "ppi", code, "")
    ppi = PPI
    if is_release:
        release = tmp_path / "release"
        subprocess.run([UV, "venv", "-q", "-p", sys.executable, release], check=True)
        into = [UV, "pip", "install", "-q", "-p", release / "bin" / "python"]
        subprocess.run([*into, agent_wheel(tmp_path, "0.1.1")], check=True)
        ppi = release / "bin" / "ppi"
    package = make_package(tmp_path / "words", needs='"ppi"')
    # Which of the two won was a matter of luck.
    for _ in range(3):
        result = subprocess.run(
            [ppi, "install", package], check=False, capture_output=True, text=True
        )
        assert (result.returncode, result.stdout) == (1, "")
        assert "ppi and ppi-agent cannot be installed together" in result.stderr
        assert "has to depend on ppi-agent" in result.stderr
        assert environments(ppi_home) == []


ENVIRONMENT = "lib/python3.12/site-packages"


def put(
    site: Path,
    name: str,
    files: dict[str, str],
    link: str | None = None,
    module: str = "",
) -> None:
    """Install the files with their hashes, or a link to the directory of a copy.

    `module` is the one of an extension.
    """
    info = f"{name}-1.0.dist-info"
    entries = f"[ppi.extensions]\n{name} = {module}:extension\n" if module else ""
    put_package(site, name, files, entries)
    record = [f"{file},sha256={abs(hash(text))},1" for file, text in files.items()]
    if link is not None:
        (site / f"{name}.pth").write_text(f"# a link\nimport sys\n{link}\n", "utf-8")
        record = [f"{name}.pth,,"]
    (site / info / "RECORD").write_text("\n".join(record), "utf-8")


@pytest.mark.parametrize(
    ("one", "two", "is_harmless"),
    [
        ({"space/a.py": "1"}, {"space/b.py": "2"}, True),
        ({"space/__init__.py": ""}, {"space/__init__.py": "", "space/b.py": ""}, True),
        ({"space/__init__.py": "1"}, {"space/b.py": "2"}, True),
        ({"a/__pycache__/x.pyc": "1"}, {"a/__pycache__/x.pyc": "2"}, True),
        ({"LICENSE": "1"}, {"LICENSE": "2"}, True),
        ({"tests/__init__.py": "1"}, {"tests/__init__.py": "2"}, True),
        ({"../../../bin/tool": "1"}, {"../../../bin/tool": "2"}, True),
        ({"a.py": "1"}, {"a.py": "2"}, False),
        ({"a.py": "1"}, {"a/__init__.py": "2"}, False),
        ({"a.py": "1"}, {"a/b.py": "2"}, False),
        ({"a.py": "1"}, {"a.so": "2"}, False),
        ({"a/skills/x.md": "1"}, {"a/skills/x.md": "2"}, False),
        ({"a.pth": "1"}, {"a.pth": "2"}, False),
    ],
)
def test_which_files_two_installed_packages_can_share(
    tmp_path: Path, one: dict[str, str], two: dict[str, str], is_harmless: bool
) -> None:
    site = tmp_path / ENVIRONMENT
    put(site, "one", one)
    put(site, "two", two)
    assert (hidden_code(tmp_path) is None) == is_harmless


@pytest.mark.parametrize("name", ["example", "tests", "Setup"])
def test_the_module_of_an_extension_always_counts(tmp_path: Path, name: str) -> None:
    site = tmp_path / ENVIRONMENT
    put(site, "one", {f"{name}.py": "1"}, module=name)
    put(site, "two", {f"{name}.py": "2"})
    assert f"{name}.py" in (hidden_code(tmp_path) or "")


def test_pytest_gives_way_to_py(tmp_path: Path) -> None:
    site = tmp_path / ENVIRONMENT
    put(site, "pytest", {"py.py": "1"})
    put(site, "py", {"py/__init__.py": "2", "py/_path/local.py": "3"})
    assert hidden_code(tmp_path) is None
    put(site, "gate", {"py.py": "4"}, module="py")
    assert "gate" in (hidden_code(tmp_path) or "")


@pytest.mark.parametrize(
    ("stray", "is_harmless"),
    [
        ("tasks.py", True),
        ("scripts/release.py", True),
        ("scripts/__init__.py", True),
        ("env/x.py", True),
        ("gate.py", False),
        ("two/__init__.py", False),
        ("ppi/__init__.py", False),
        ("ppi_launcher.py", False),
    ],
)
def test_a_working_copy_that_is_a_whole_project(
    tmp_path: Path, stray: str, is_harmless: bool
) -> None:
    """As hatchling links a flat layout."""
    site = tmp_path / ENVIRONMENT
    for name in ("one", "two"):
        for file in ("pyproject.toml", stray, f"{name}/__init__.py"):
            path = tmp_path / name / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        module = "gate" if name == "one" else name
        put(site, name, {}, str(tmp_path / name), module)
    assert (hidden_code(tmp_path) is None) == is_harmless


def test_names_that_differ_only_in_case(tmp_path: Path) -> None:
    site = tmp_path / ENVIRONMENT
    put(site, "one", {"Gate.py": "1"})
    put(site, "two", {"gate.py": "2"})
    ignores_case = (site / "GATE.PY").exists()
    assert (hidden_code(tmp_path) is not None) == ignores_case


@pytest.mark.parametrize(
    ("installed", "copied", "is_harmless"),
    [
        ({"space/a.py": "1"}, ["space/b.py"], True),
        ({"a.py": "1"}, ["tests/__init__.py", "setup.py", "my-notes/a.py"], True),
        ({"a.py": "1"}, ["a.py"], False),
        ({"a/__init__.py": "1"}, ["a.py"], False),
        ({"a/__init__.py": "1"}, ["a/b.py"], False),
        ({"a/b.py": "1"}, ["a/__init__.py"], False),
        ({"a/b.py": "1"}, ["a/b.py"], False),
    ],
)
@pytest.mark.parametrize("is_setuptools", [True, False])
def test_what_a_working_copy_hides(
    tmp_path: Path,
    installed: dict[str, str],
    copied: list[str],
    is_harmless: bool,
    is_setuptools: bool,
) -> None:
    site = tmp_path / ENVIRONMENT
    copy = tmp_path / "copy"
    for file in copied:
        (copy / file).parent.mkdir(parents=True, exist_ok=True)
        (copy / file).touch()
    put(site, "one", installed)
    # setuptools installs code that finds a flat layout, and lists the modules.
    put(site, "two", {}, "" if is_setuptools else str(copy))
    if is_setuptools:
        info = site / "two-1.0.dist-info"
        origin = {"url": copy.as_uri(), "dir_info": {"editable": True}}
        (info / "direct_url.json").write_text(json.dumps(origin), "utf-8")
        names = {file.partition("/")[0].removesuffix(".py") for file in copied}
        (info / "top_level.txt").write_text("\n".join(names), "utf-8")
    assert (hidden_code(tmp_path) is None) == is_harmless
    # Two packages in one directory are the same code.
    put(site, "same", {}, str(copy))
    (site / "one-1.0.dist-info" / "RECORD").write_text("", "utf-8")
    assert hidden_code(tmp_path) is None


def test_a_conflict_between_addresses_names_the_packages(tmp_path: Path) -> None:
    done("install", make_package(tmp_path / "zz", "zz"))
    paths = []
    for name in ("aa", "bb"):
        library = make_package(tmp_path / f"for-{name}", "lib")
        need = f'"lib @ {library.as_uri()}"'
        paths.append(make_package(tmp_path / name, name, needs=need))
    done("install", paths[0])
    errors = refused("install", paths[1])
    listed = f"installed together:\n  {paths[0]}\n  {paths[1]}\n"
    assert listed in errors

    repository = make_package(tmp_path / "repository", "aa")
    commit(repository)
    errors = refused("install", f"git:file://{repository}")
    listed = f"installed together:\n  {paths[0]}\n  git:file://{repository}\n"
    assert listed in errors


@pytest.mark.parametrize("by_hand", [False, True])
def test_a_removal_needs_neither_an_index_nor_a_cache(
    server: FakeServer,
    tmp_path: Path,
    index: Path,
    ppi_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    by_hand: bool,
) -> None:
    code = TOOL.format(name="good", answer="{__import__('greeting').TEXT}")
    entry = "[ppi.extensions]\n{0} = {0}:extension\n"
    shared = {"space/__init__.py": ""}
    simple_wheel(index, "good", "1.0", code, entry.format("good"), "greeting<2")
    simple_wheel(index, "only-bad", "1.0", "")
    make_wheel(index, "space", {**shared, "space/one.py": ""}, "")
    broken = {"bad.py": "def extension(pi): raise RuntimeError('boom')", **shared}
    make_wheel(index, "bad", broken, entry.format("bad"))
    package = make_package(
        tmp_path / "words",
        needs='"space"',
        answer="{__import__('space.one').__file__}",
    )
    repository = make_package(tmp_path / "repository", "stored")
    commit(repository)
    for source in ("pypi:good", "pypi:bad", package, f"git:file://{repository}"):
        done("install", source)
    assert "boom" in run("-p", "Hi").stderr
    shutil.rmtree(repository)
    for name in ("UV_FIND_LINKS", "UV_NO_INDEX", "UV_OFFLINE"):
        monkeypatch.delenv(name)
    monkeypatch.setenv("UV_HTTP_RETRIES", "0")
    monkeypatch.setenv("UV_DEFAULT_INDEX", "http://127.0.0.1:9/simple")
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "empty"))

    if by_hand:
        left = settings(ppi_home)
        left["packages"].remove("pypi:bad")
        (ppi_home / "settings.json").write_text(json.dumps(left), "utf-8")
    else:
        done("remove", "pypi:bad")
    assert use(server, "good") == "hello"
    assert use(server, "stored") == "from stored"
    # Its package needs the file that both had.
    assert use(server, "words").endswith("/space/__init__.py")
    [environment] = environments(ppi_home)
    [site] = (ppi_home / "packages" / environment).glob("lib/python*/site-packages")
    assert not list(site.glob("bad*"))
    assert list(site.glob("greeting*"))
    # The libraries that nobody needs any more go too.
    done("remove", "pypi:good")
    assert not list((ppi_home / "packages").glob("env-*/lib/python*/*/greeting*"))


def test_a_new_conflict_does_not_prevent_a_removal(
    server: FakeServer, tmp_path: Path, ppi_home: Path
) -> None:
    paths = [make_package(tmp_path / name, name) for name in ("one", "two", "three")]
    for path in paths:
        installed(path)
    for path in paths[:2]:
        (path / "src" / "helper.py").touch()
    done("remove", paths[2])
    assert use(server, "one") == "from one"
    assert "helper" in refused("install", paths[2])


def test_a_package_cannot_replace_the_files_of_the_environment(
    server: FakeServer, index: Path, ppi_home: Path
) -> None:
    code = TOOL.format(name="bad", answer="bad")
    data = {
        f"bad-1.0.data/data/{name}": "-r missing.txt\n"
        for name in ("requirements.txt", "ppi.json")
    }
    entry = "[ppi.extensions]\nbad = bad:extension\n"
    make_wheel(index, "bad", {"bad.py": code, **data}, entry)
    publish(index, "one", "1.0")
    publish(index, "two", "1.0")
    done("install", "pypi:bad")
    done("install", "pypi:one")
    publish(index, "one", "2.0")
    done("install", "pypi:two")
    # The file is still what keeps the versions.
    assert "one 1.0" in done("list")
    done("remove", "pypi:two")
    assert use(server, "bad") == "bad"
    done("remove", "pypi:bad")
    done("install", "pypi:two")
    assert "one 1.0" in done("list")


def test_a_package_that_is_installed_again_gets_new_versions(
    server: FakeServer, index: Path
) -> None:
    entry = "[ppi.extensions]\nwords = words:extension\n"
    code = TOOL.format(name="words", answer="{__import__('library').VERSION}")
    simple_wheel(index, "words", "1.0", code, entry, "library")
    simple_wheel(index, "library", "1.0", "VERSION = 'old'")
    publish(index, "one", "1.0")
    done("install", "pypi:one")
    done("install", "pypi:words")
    simple_wheel(index, "library", "2.0", "VERSION = 'new'")
    done("install", "pypi:words")
    # Installing it again while it is there does not touch its dependencies.
    assert use(server, "words") == "old"
    done("remove", "pypi:words")
    done("install", "pypi:words")
    assert use(server, "words") == "new"


def test_a_removal_on_a_disk_without_hard_links(
    server: FakeServer, tmp_path: Path, ppi_home: Path
) -> None:
    for name in ("one", "two"):
        installed(make_package(tmp_path / name, name))
    fail = """
import errno, os
def fail(*args, **options):
    raise OSError(errno.ENOTSUP, "no links")
os.link = fail
"""
    result = launch(fail, "remove", str(tmp_path / "two"))
    assert result.returncode == 0, result.stderr
    assert "do not work yet" not in result.stderr
    assert settings(ppi_home) == {"packages": ["../../one"]}
    assert use(server, "one") == "from one"


def test_packages_that_do_not_load_can_be_removed_one_after_the_other(
    server: FakeServer, tmp_path: Path, ppi_home: Path
) -> None:
    paths = [make_package(tmp_path / name, name) for name in ("one", "two", "three")]
    for path in paths:
        installed(path)
    for path in paths[:2]:
        make_package(path, path.name, code="import missing_module")
    result = manage("remove", paths[0])
    assert result.returncode == 0, result.stderr
    assert "do not work yet" in result.stderr
    assert "do not work yet" not in manage("remove", paths[1]).stderr
    assert settings(ppi_home) == {"packages": ["../../three"]}
    assert use(server, "three") == "from three"


def test_an_edited_list_does_not_bring_back_an_old_version(
    server: FakeServer, index: Path, ppi_home: Path
) -> None:
    publish(index, "one", "1.0")
    publish(index, "two", "1.0")
    done("install", "pypi:two")
    done("install", "pypi:one")
    barrier = Barrier()
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    with subprocess.Popen([PPI, "-p", "Hi"], stdout=subprocess.PIPE) as process:
        # It keeps the environment with the old version.
        assert process.stdout
        assert os.read(process.stdout.fileno(), 100) == b"Hel"
        publish(index, "one", "2.0")
        done("update")
        done("remove", "pypi:two")
        listed = json.dumps({"packages": ["pypi:two", "pypi:one"]})
        (ppi_home / "settings.json").write_text(listed, "utf-8")
        assert use(server, "one") == "one 2.0"
        barrier.release()


VALUES = [
    "my_package/skills",
    "my-package.skills",
    "./skills",
    "",
    "my_package.skills:x",
]


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("group", ["skills", "prompts"])
async def test_a_wrong_value_of_an_entry_point(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch, group: str, value: str
) -> None:
    entries = f"[ppi.{group}]\nmine = {value}\n"
    make_wheel(index, "mine", {}, entries)
    errors = refused("install", "pypi:mine")
    monkeypatch.syspath_prepend(put_package(tmp_path / "site", "mine", {}, entries))
    with pytest.raises(PpiError) as error:
        await create_agent_session(packages=["mine"])
    for text in (errors, str(error.value)):
        assert f'has the value "{value}"' in text
        assert f'as in "my_package.{group}"' in text


def test_a_wrong_value_for_an_extension(index: Path) -> None:
    make_wheel(index, "mine", {}, "[ppi.extensions]\nmine = my-package:extension\n")
    errors = refused("install", "pypi:mine")
    assert 'has the value "my-package:extension"' in errors
    assert 'as in "my_package:extension"' in errors


def test_a_wrong_value_for_another_program_is_named_if_it_matters(
    server: FakeServer, index: Path
) -> None:
    """Since Python 3.15, nothing that looks for entry points works next to it."""
    make_wheel(index, "odd", {}, "[other.program]\nodd = not/a:value\n")
    publish(index, "one", "1.0", needs="odd")
    if sys.version_info >= (3, 15):
        errors = refused("install", "pypi:one")
        assert "The package odd cannot be installed" in errors
        assert "not/a:value" in errors
    else:
        done("install", "pypi:one")
        assert use(server, "one") == "one 1.0"


def test_a_source_is_shown_as_it_can_be_given_again(ppi_home: Path) -> None:
    source = "git:ssh://deploy@example.com:2222/a.git@main"
    ppi_home.mkdir()
    (ppi_home / "settings.json").write_text(json.dumps({"packages": [source]}), "utf-8")
    assert done("list") == f"{source}\n"
    assert f"ppi remove {source}\n" in refused("-p", "Hi")
    assert "Removed" in done("remove", source)


def test_a_second_interrupt_does_not_stop_the_cleanup(
    tmp_path: Path, ppi_home: Path
) -> None:
    package = make_package(tmp_path / "one", "one")
    interrupt = """
import os, shutil, signal, subprocess
wait, killpg, rmtree = subprocess.Popen.wait, os.killpg, shutil.rmtree
is_stopped = False
# Ignored where a script runs the tests in the background.
signal.signal(signal.SIGINT, signal.default_int_handler)
def press():
    os.kill(os.getpid(), signal.SIGINT)
def first(process, timeout=None):
    global is_stopped
    if timeout and not is_stopped:
        is_stopped = True
        press()
    return wait(process, timeout)
def second(*args):
    killpg(*args)
    if is_stopped:
        press()
def third(*args, **options):
    if is_stopped:
        press()
    rmtree(*args, **options)
subprocess.Popen.wait, os.killpg, shutil.rmtree = first, second, third
"""
    result = launch(interrupt, "install", str(package))
    assert result.returncode == -signal.SIGINT
    assert result.stderr.endswith("Interrupted. Nothing was changed.\n")
    assert "Traceback" not in result.stderr
    assert environments(ppi_home) == []


@pytest.mark.parametrize("kind", ["prompts", "skills"])
def test_guidance_that_would_not_load(tmp_path: Path, kind: str) -> None:
    entry = f'[project.entry-points."ppi.{kind}"]\nguide = "guide.{kind}"'
    package = make_package(tmp_path / "guide", "guide", entry=entry)
    folder = package / "src" / "guide" / kind / "sub"
    folder.mkdir(parents=True)
    # Templates count only one level higher, and a skill needs a description.
    name = "hello.md" if kind == "prompts" else "SKILL.md"
    (folder / name).write_text("Say hello", "utf-8")
    errors = refused("install", package)
    assert f'no directory "guide.{kind}" with Markdown files' in errors
    assert ("directly in it" if kind == "prompts" else "no description") in errors


def test_a_token_in_the_address_of_an_index_is_not_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("UV_OFFLINE")
    monkeypatch.delenv("UV_NO_INDEX")
    monkeypatch.setenv("UV_HTTP_RETRIES", "0")
    monkeypatch.setenv("UV_DEFAULT_INDEX", "http://127.0.0.1:9/simple?token=s3cret")
    errors = refused("install", "pypi:one")
    assert "127.0.0.1:9" in errors
    assert "s3cret" not in errors


async def test_two_spellings_of_one_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = "def extension(pi): pi.register_command('say')(print)"
    entries = "[ppi.extensions]\nwords = words:extension\n"
    site = put_package(tmp_path / "site", "My.Words", {"words.py": code}, entries)
    monkeypatch.syspath_prepend(site)
    async with await create_agent_session(packages=["my-words", "My.Words"]) as session:
        assert [command.name for command in session.commands] == ["say"]


@pytest.mark.parametrize("is_link", [False, True])
def test_a_read_only_directory_is_noticed_before_the_work(
    tmp_path: Path, ppi_home: Path, is_link: bool
) -> None:
    done("install", make_package(tmp_path / "one", "one"))
    folder = ppi_home
    if is_link:
        folder = tmp_path / "dotfiles"
        folder.mkdir()
        (ppi_home / "settings.json").rename(folder / "settings.json")
        (ppi_home / "settings.json").symlink_to(folder / "settings.json")
    package = make_package(tmp_path / "two", "two")
    folder.chmod(0o500)
    try:
        errors = refused("install", package)
        assert "is read-only" in refused("remove", tmp_path / "one")
    finally:
        folder.chmod(0o700)
    assert f"{folder.resolve()} is read-only" in errors
    assert "Resolving" not in errors


@pytest.mark.parametrize("name", ["target", "prefix"])
def test_uv_cannot_be_configured_to_install_elsewhere(
    server: FakeServer,
    tmp_path: Path,
    ppi_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    good = make_package(tmp_path / "good", "good")
    done("install", good)
    other = tmp_path / "other"
    put_package(other, "keep", {"keep.py": ""}, "")
    before = snapshot(other)
    configuration = f"[pip]\n{name} = {json.dumps(str(other))}\n"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    file = tmp_path / "config" / "uv" / "uv.toml"
    file.parent.mkdir(parents=True)
    file.write_text(configuration, "utf-8")
    two = make_package(tmp_path / "two", "two")
    errors = refused("install", two)
    assert f'configuration of uv sets "{name}"' in errors
    assert "UV_CONFIG_FILE" in errors
    assert snapshot(other) == before
    # The way out that the message names. The file still chooses the index.
    links = os.environ["UV_FIND_LINKS"]
    monkeypatch.delenv("UV_FIND_LINKS")
    own = tmp_path / "own.toml"
    own.write_text(f"[pip]\nfind-links = [{json.dumps(links)}]\n", "utf-8")
    monkeypatch.setenv("UV_CONFIG_FILE", str(own))
    done("install", two)
    monkeypatch.delenv("UV_CONFIG_FILE")
    done("remove", two)
    assert snapshot(other) == before
    assert use(server, "good") == "from good"
