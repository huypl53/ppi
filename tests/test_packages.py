import fcntl
import json
import os
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Callable
from importlib.metadata import EntryPoint
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, anthropic_reply, anthropic_tools
from test_cli import PPI, run
from test_interactive import opened
from wheels import SOURCES, agent_wheel, dependency_wheels, simple_wheel

from ppi import ExtensionError, create_agent_session

# Each test builds environments, and a slow disk must not fail it.
pytestmark = pytest.mark.timeout(180)

UV = PPI.with_name("uv")
ENTRY = '[project.entry-points."ppi.extensions"]\n'
TOOL = """
import os
import sys

import ppi


def extension(pi):
    @pi.register_tool
    def {name}() -> str:
        "Say something."
        return f"{answer}"
"""


@pytest.fixture(scope="session")
def wheels(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("wheels")
    dependency_wheels(folder)
    simple_wheel(folder, "greeting", "1.0", "TEXT = 'hello'")
    simple_wheel(folder, "greeting", "2.0", "TEXT = 'goodbye'")
    code = TOOL.format(name="chatty", answer="hi")
    entry = "[ppi.extensions]\nchatty = chatty:extension\n"
    simple_wheel(folder, "chatty", "1.0", code, entry)
    return folder


@pytest.fixture(scope="session")
def cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("cache")


@pytest.fixture(autouse=True)
def offline(wheels: Path, cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in [name for name in os.environ if name.startswith("UV_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_NO_INDEX", "1")
    monkeypatch.setenv("UV_FIND_LINKS", str(wheels))
    monkeypatch.setenv("UV_CACHE_DIR", str(cache))
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)


@pytest.fixture
def ppi_home(tmp_path: Path) -> Path:
    return tmp_path / "home" / ".ppi"


def make_package(
    path: Path,
    name: str = "words",
    *,
    answer: str = "from {name}",
    code: str | None = None,
    needs: str = "",
    entry: str | None = None,
) -> Path:
    """A package with one tool, both called `name`."""
    module = path / "src" / name
    module.mkdir(parents=True, exist_ok=True)
    answer = answer.replace("{name}", name)
    source = TOOL.format(name=name, answer=answer) if code is None else code
    (module / "__init__.py").write_text(source, encoding="utf-8")
    if entry is None:
        entry = f'{ENTRY}{name} = "{name}:extension"'
    (path / "pyproject.toml").write_text(
        f"""
[project]
name = "{name}"
version = "1.0"
dependencies = [{needs}]
{entry}
[build-system]
requires = ["uv_build"]
build-backend = "uv_build"
""",
        encoding="utf-8",
    )
    return path


def install(path: Path | str, ppi: Path = PPI) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [ppi, "install", path], check=False, capture_output=True, text=True, timeout=120
    )


def installed(path: Path | str) -> str:
    result = install(path)
    assert result.returncode == 0, result.stderr
    return result.stdout


def use(server: FakeServer, tool: str, *command: str | Path) -> str:
    """What the tool returns to the model in a new process."""
    server.reply(*anthropic_tools((tool, {})))
    server.reply(*anthropic_reply("Done"))
    result = subprocess.run(
        [*(command or (PPI,)), "-p", "Go"],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (result.returncode, result.stdout) == (0, "Done\n"), result.stderr
    content = server.requests[-1].body["messages"][-1]["content"][0]["content"]
    return content if isinstance(content, str) else content[0]["text"]


def settings(ppi_home: Path) -> dict[str, Any]:
    return json.loads((ppi_home / "settings.json").read_text(encoding="utf-8"))


def snapshot(folder: Path) -> dict[str, bytes | None]:
    return {
        str(path): path.read_bytes() if path.is_file() else None
        for path in folder.rglob("*")
    }


def test_an_installed_package_works_and_the_project_is_untouched(
    server: FakeServer,
    tmp_path: Path,
    ppi_home: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = tmp_path / "project"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", ".venv"], check=True)
    monkeypatch.setenv("VIRTUAL_ENV", str(project / ".venv"))
    # Neither code nor settings of the project may have a say in this.
    for name in ("json", "ppi", "httpx", "greeting", "words", "ppi_launcher"):
        (project / f"{name}.py").write_text("raise SystemExit('trap')", "utf-8")
    (project / "pyproject.toml").write_text("[tool.uv]\nrequired-version='0'", "utf-8")
    before = snapshot(project)
    make_package(
        tmp_path / "my [päck]  1%20 $HOME",
        needs='"greeting<2"',
        answer="{__import__('greeting').TEXT} {sys.prefix} {ppi.__file__} {os.getcwd()}",
    )

    result = install("../my [päck]  1%20 $HOME/")
    assert result.returncode == 0, result.stderr
    assert "all the rights of your user account" in result.stderr
    assert "words" in result.stdout
    assert settings(ppi_home) == {"packages": ["../../my [päck]  1%20 $HOME"]}

    text, prefix, agent, cwd = use(server, "words").split(" ")
    assert text == "hello"
    assert Path(prefix).parent == ppi_home / "packages"
    assert Path(agent) == SOURCES / "ppi" / "__init__.py"
    assert Path(cwd).samefile(project)
    assert snapshot(project) == before


def test_a_package_loads_in_a_conversation(server: FakeServer, tmp_path: Path) -> None:
    installed(make_package(tmp_path / "words"))
    server.reply(*anthropic_tools(("words", {})))
    server.reply(*anthropic_reply("Done"))
    with opened() as window:
        window.send("Go")
        assert "✓ words\n  from words" in window.wait("Done")
        window.wait_until_idle()
        window.send("/quit")
        assert window.leave() == 0


def test_flags_and_commands_of_a_package(
    server: FakeServer, tmp_path: Path, ppi_home: Path
) -> None:
    code = """
def extension(pi):
    pi.register_flag("tone", type=str, description="How to speak")

    @pi.register_command("say")
    def say(args, ctx):
        pi.send_user_message(f"{args}, {pi.get_flag('tone')}")
"""
    path = make_package(tmp_path / "words", code=code)
    installed(path)
    assert "--tone VALUE How to speak" in " ".join(run("--help").stdout.split())
    server.reply(*anthropic_reply("Done"))
    result = run("--tone", "softly", "-p", "/say it")
    assert (result.returncode, result.stdout) == (0, "Done\n"), result.stderr
    sent = server.requests[-1].body["messages"][-1]["content"][-1]["text"]
    assert sent == "it, softly"
    # The help does not install anything, and works without the package.
    (ppi_home / "packages" / "current").unlink()
    result = run("--help")
    assert (result.returncode, result.stderr) == (0, "")
    assert "--tone" not in result.stdout


def test_edits_apply_after_a_restart_and_new_extensions_after_a_reinstall(
    server: FakeServer, tmp_path: Path, ppi_home: Path
) -> None:
    package = make_package(tmp_path / "package", answer="old")
    installed(package)
    assert use(server, "words") == "old"
    make_package(package, answer="edited")
    # Of another length, because Python may miss an edit within the same second.
    assert use(server, "words") == "edited"
    # Through a link it is still the same package.
    (tmp_path / "link").symlink_to(package)
    make_package(
        package,
        entry=f'{ENTRY}one = "words:extension"\ntwo = "words:extension"',
    )
    # Python keeps two slashes at the start of a path.
    assert "one, two" in installed(f"/{tmp_path / 'link'}")
    assert settings(ppi_home) == {"packages": ["../../link"]}


def test_other_settings_their_link_and_permissions_are_kept(
    tmp_path: Path, ppi_home: Path
) -> None:
    make_package(tmp_path / "one", "one")
    make_package(tmp_path / "two", "two")
    ppi_home.mkdir()
    dotfile = tmp_path / "dotfile.json"
    text = '{"é": "\\ud800", "x": {"y": [1.5, null]}, "packages": ["~/../one"], "z": 1}'
    dotfile.write_text(text, "utf-8")
    dotfile.chmod(0o640)
    (ppi_home / "settings.json").symlink_to(dotfile)
    installed(tmp_path / "two")
    assert (ppi_home / "settings.json").is_symlink()
    assert stat.S_IMODE(dotfile.stat().st_mode) == 0o640
    new = settings(ppi_home)
    assert new == {**json.loads(text), "packages": ["~/../one", "../../two"]}
    assert list(new) == ["é", "x", "packages", "z"]
    assert "é" in dotfile.read_text("utf-8")


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"needs": '"greeting>=2"'}, "greeting"),
        ({"needs": '"pydantic<2"'}, "ppi-agent"),
        ({"code": "import missing_module"}, "No module named 'missing_module'"),
        ({"code": "raise SystemExit(0)"}, "SystemExit"),
        ({"code": "import os; os._exit(0)"}, "ended the process"),
        ({"code": "extension = 1"}, "is not a function"),
        ({"entry": ""}, "ppi.extensions"),
        ({"entry": ENTRY + 'bad = "missing_module:extension"'}, "bad/pyproject.toml"),
        ({"entry": ENTRY + 'bad = "bad:missing"'}, "bad/pyproject.toml"),
        ({"code": "def broken("}, "SyntaxError: '(' was never closed (__init__.py"),
        ({"name": "bad#"}, "Rename the directory"),
    ],
)
def test_a_failed_install_changes_nothing(
    server: FakeServer,
    tmp_path: Path,
    ppi_home: Path,
    changes: dict[str, str],
    reason: str,
) -> None:
    installed(make_package(tmp_path / "good", "good", needs='"greeting<2"'))
    before = (ppi_home / "settings.json").read_bytes()
    folders = sorted((ppi_home / "packages").iterdir())
    result = install(
        make_package(tmp_path / changes.pop("name", "bad"), "bad", **changes)
    )
    assert (result.returncode, result.stdout) == (1, "")
    assert reason in result.stderr
    assert "Nothing was changed" in result.stderr
    assert "Traceback" not in result.stderr
    assert (ppi_home / "settings.json").read_bytes() == before
    assert sorted((ppi_home / "packages").iterdir()) == folders
    assert use(server, "good") == "from good"


@pytest.mark.parametrize("bad", ["", "missing", "file.py", "empty"])
def test_what_is_not_a_package_is_refused(
    tmp_path: Path, ppi_home: Path, bad: str
) -> None:
    (tmp_path / "project" / "file.py").touch()
    (tmp_path / "project" / "empty").mkdir()
    result = install(bad)
    assert (result.returncode, result.stdout) == (1, "")
    assert "Traceback" not in result.stderr
    assert not (ppi_home / "settings.json").exists()


@pytest.mark.parametrize(
    "text", ["{", "[]", '{"packages": "one"}', '{"packages": [{"source": "one"}]}']
)
def test_settings_that_cannot_be_used_are_left_alone(
    tmp_path: Path, ppi_home: Path, text: str
) -> None:
    ppi_home.mkdir()
    (ppi_home / "settings.json").write_text(text, "utf-8")
    result = install(make_package(tmp_path / "package"))
    assert result.returncode == 1
    assert "settings.json" in result.stderr
    assert (ppi_home / "settings.json").read_text("utf-8") == text
    # Going on without the packages could mean without a permission gate.
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert "settings.json" in result.stderr


def test_read_only_settings_are_not_replaced(tmp_path: Path, ppi_home: Path) -> None:
    ppi_home.mkdir()
    (ppi_home / "settings.json").write_text("{}", "utf-8")
    (ppi_home / "settings.json").chmod(0o400)
    result = install(make_package(tmp_path / "package"))
    assert result.returncode == 1
    assert "read-only" in result.stderr
    assert (ppi_home / "settings.json").read_text("utf-8") == "{}"


@pytest.mark.parametrize(
    "variable", ["UV_PROJECT", "UV_WORKING_DIR", "UV_WORKING_DIRECTORY"]
)
def test_the_project_cannot_choose_where_packages_come_from(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variable: str
) -> None:
    simple_wheel(tmp_path / "project", "greeting", "9.0", "TEXT = 'fake'")
    links = "[tool.uv]\nfind-links = ['.']"
    (tmp_path / "project" / "pyproject.toml").write_text(links, "utf-8")
    monkeypatch.setenv(variable, str(tmp_path / "project"))
    answer = "{__import__('greeting').TEXT}"
    installed(make_package(tmp_path / "words", needs='"greeting"', answer=answer))
    assert use(server, "words") == "goodbye"


def launch(before: str, *args: str) -> subprocess.CompletedProcess[str]:
    """Run ppi after other code, which can make something fail."""
    code = f"import sys\n{before}\nimport ppi_launcher\nsys.exit(ppi_launcher.main())"
    command = [sys.executable, "-c", code, *args]
    return subprocess.run(
        command, check=False, capture_output=True, text=True, timeout=120
    )


def test_a_missing_uv_is_explained(tmp_path: Path, ppi_home: Path) -> None:
    package = make_package(tmp_path / "package")
    hide = """
from importlib.metadata import Distribution, PackageNotFoundError
find = Distribution.from_name.__func__
def hide(cls, name):
    if name == "uv":
        raise PackageNotFoundError(name)
    return find(cls, name)
Distribution.from_name = classmethod(hide)
"""
    results = [launch(hide, "install", str(package))]
    (ppi_home / "settings.json").write_text(
        json.dumps({"packages": [str(package)]}), "utf-8"
    )
    results.append(launch(hide, "-p", "Hi"))
    for result in results:
        assert (result.returncode, result.stdout) == (1, "")
        assert "uv is missing. Install ppi-agent again" in result.stderr
        assert "Traceback" not in result.stderr


def test_a_package_counts_once(
    server: FakeServer, tmp_path: Path, ppi_home: Path
) -> None:
    package = make_package(tmp_path / "cas")
    other = tmp_path / "CAS"
    if not other.exists():
        other.symlink_to(package)  # Not needed where the case does not matter.
    installed(package)
    installed(other)
    assert settings(ppi_home) == {"packages": ["../../CAS"]}

    (tmp_path / "link").symlink_to(package)
    entries = [str(tmp_path / name) for name in ("cas", "cas", "CAS", "link")]
    (ppi_home / "settings.json").write_text(json.dumps({"packages": entries}), "utf-8")
    code = "print('loaded', file=__import__('sys').stderr)"
    make_package(package, code=f"def extension(pi):\n    {code}")
    server.reply(*anthropic_reply("Hello"))
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Hello\n"), result.stderr
    assert result.stderr.splitlines().count("loaded") == 1


def test_extensions_of_a_dependency_do_not_load(
    server: FakeServer, tmp_path: Path
) -> None:
    installed(make_package(tmp_path / "words", needs='"chatty"'))
    assert use(server, "words") == "from words"
    assert [tool["name"] for tool in server.requests[0].body["tools"]] == [
        *("read", "bash", "edit", "write", "words")
    ]


def test_help_and_version_work_without_the_packages(
    tmp_path: Path, ppi_home: Path
) -> None:
    broken = make_package(tmp_path / "broken", "broken", code="import missing_module")
    ppi_home.mkdir()
    for packages in ("text", ["missing"], [str(broken)]):
        text = json.dumps({"packages": packages})
        (ppi_home / "settings.json").write_text(text, "utf-8")
        for option in ("--help", "-h", "--version"):
            result = run(option)
            assert (result.returncode, result.stderr) == (0, "")
            assert result.stdout
        # Here they are the value of an option, or the prompt.
        for args in (["-p", "Hi", "--name=--help"], ["-p", "--", "--version"]):
            result = run(*args)
            assert (result.returncode, result.stdout) == (1, "")
            assert ("settings.json" in result.stderr) == (packages == "text")
            assert ("ppi remove" in result.stderr) == (packages != "text")


def test_a_name_that_stdout_cannot_show(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONIOENCODING", "ascii")
    assert "d\\xe9 with: words" in installed(make_package(tmp_path / "dé"))


def test_an_install_waits_for_another_one(tmp_path: Path, ppi_home: Path) -> None:
    (ppi_home / "packages").mkdir(parents=True)
    package = make_package(tmp_path / "package")
    with (ppi_home / "packages" / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with subprocess.Popen(
            [PPI, "install", package], stderr=subprocess.PIPE, text=True
        ) as process:
            assert process.stderr
            assert "Installing" in process.stderr.readline()
            assert "Waiting for another ppi" in process.stderr.readline()
            assert not (ppi_home / "settings.json").exists()
            fcntl.flock(lock, fcntl.LOCK_UN)
            process.stderr.read()
    assert process.returncode == 0
    assert settings(ppi_home) == {"packages": ["../../package"]}


@pytest.mark.parametrize("has_package", [True, False])
def test_settings_that_cannot_be_saved_leave_the_old_environment(
    tmp_path: Path, ppi_home: Path, has_package: bool
) -> None:
    if has_package:
        installed(make_package(tmp_path / "good", "good"))
    before = snapshot(ppi_home)
    link = ppi_home / "packages" / "current"
    target = os.readlink(link) if has_package else None
    fail = """
import os
replace = os.replace
def fail(source, target):
    if os.path.basename(target) == "settings.json":
        raise OSError("the disk is gone")
    replace(source, target)
os.replace = fail
"""
    result = launch(fail, "install", str(make_package(tmp_path / "bad", "bad")))
    assert result.returncode == 1
    assert "the disk is gone" in result.stderr
    assert (os.readlink(link) if link.is_symlink() else None) == target
    if has_package:
        assert snapshot(ppi_home) == before


def test_settings_edited_during_an_install_are_kept(
    tmp_path: Path, ppi_home: Path
) -> None:
    ppi_home.mkdir()
    (ppi_home / "settings.json").write_text('{"a": 1}', "utf-8")
    # The install imports it after it has read the settings for the first time.
    code = f"""
with open({str(ppi_home / "settings.json")!r}, "w") as file:
    file.write('{{"b": 2}}')
def extension(pi): ...
"""
    installed(make_package(tmp_path / "package", code=code))
    assert settings(ppi_home) == {"b": 2, "packages": ["../../package"]}


def test_a_package_cannot_bring_another_agent(
    server: FakeServer, tmp_path: Path
) -> None:
    make_package(tmp_path / "agent", "ppi_agent")
    source = "\n[tool.uv.sources]\nppi-agent = { path = '../agent' }"
    entry = f'{ENTRY}words = "words:extension"{source}'
    installed(make_package(tmp_path / "words", needs='"ppi-agent>=0.1"', entry=entry))
    assert use(server, "words") == "from words"


def wait_for(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 60
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.02)


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_an_interrupted_install_changes_nothing(
    tmp_path: Path, ppi_home: Path, number: signal.Signals
) -> None:
    code = "import os, time\nopen(os.environ['STARTED'], 'w').close()\ntime.sleep(60)"
    package = make_package(tmp_path / "slow", code=code)
    started = tmp_path / "started"
    with subprocess.Popen(
        [PPI, "install", package],
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "STARTED": str(started)},
        preexec_fn=lambda: signal.signal(number, signal.SIG_DFL),
        start_new_session=True,
    ) as process:
        wait_for(started.exists)
        # As the terminal does for Ctrl-C, while `kill` reaches only one process.
        (os.kill if number == signal.SIGTERM else os.killpg)(process.pid, number)
        _, errors = process.communicate(timeout=30)
    assert process.returncode == -number
    assert errors.endswith("Interrupted. Nothing was changed.\n")
    assert "Traceback" not in errors
    assert not (ppi_home / "settings.json").exists()
    assert [path.name for path in (ppi_home / "packages").iterdir()] == ["lock"]


def test_two_installs_at_once_both_count(
    server: FakeServer, tmp_path: Path, ppi_home: Path
) -> None:
    names = ["one", "two"]
    processes = [
        subprocess.Popen(
            [PPI, "install", make_package(tmp_path / name, name)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for name in names
    ]
    assert [process.wait(timeout=120) for process in processes] == [0, 0]
    assert sorted(settings(ppi_home)["packages"]) == ["../../one", "../../two"]
    for name in names:
        assert use(server, name) == f"from {name}"


def test_a_package_whose_directory_disappears_is_named(
    server: FakeServer, tmp_path: Path, ppi_home: Path
) -> None:
    package = make_package(tmp_path / "package")
    installed(package)
    package.rename(tmp_path / "elsewhere")
    for result in (run("-p", "Hi"), install(make_package(tmp_path / "one", "one"))):
        assert (result.returncode, result.stdout) == (1, "")
        assert f"ppi remove {package}\n" in result.stderr
    assert server.requests == []
    (ppi_home / "settings.json").write_text("{}", "utf-8")
    server.reply(*anthropic_reply("Hello"))
    assert run("-p", "Hi").stdout == "Hello\n"
    assert [tool["name"] for tool in server.requests[0].body["tools"]] == [
        *("read", "bash", "edit", "write")
    ]


def test_an_edited_list_and_another_agent_get_a_new_environment(
    server: FakeServer, wheels: Path, tmp_path: Path, ppi_home: Path
) -> None:
    make_package(tmp_path / "words", answer="{ppi.__file__}")
    ppi_home.mkdir()
    text = json.dumps({"packages": [str(tmp_path / "words")]})
    (ppi_home / "settings.json").write_text(text, "utf-8")
    assert Path(use(server, "words")).is_relative_to(SOURCES)

    bad = make_package(tmp_path / "bad", "bad", code="import missing_module")
    both = json.dumps({"packages": [str(tmp_path / "words"), str(bad)]})
    (ppi_home / "settings.json").write_text(both, "utf-8")
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert "missing_module" in result.stderr
    assert f"  ppi remove {bad}\n" in result.stderr
    (ppi_home / "settings.json").write_text(text, "utf-8")
    assert Path(use(server, "words")).is_relative_to(SOURCES)

    # An installed ppi, which is not the checkout that the environment was made with.
    release = tmp_path / "release"
    subprocess.run([UV, "venv", "-q", "-p", sys.executable, release], check=True)
    wheel = agent_wheel(tmp_path, "0.1.1")
    into = [UV, "pip", "install", "-q", "-p", release / "bin" / "python"]
    subprocess.run([*into, wheel], check=True)
    agent = Path(use(server, "words", release / "bin" / "ppi"))
    assert agent.is_relative_to(ppi_home / "packages")
    environments = list((ppi_home / "packages").glob("env-*"))
    use(server, "words", release / "bin" / "ppi")
    assert list((ppi_home / "packages").glob("env-*")) == environments


def test_the_python_of_ppi_can_differ_from_the_managed_one(
    server: FakeServer, tmp_path: Path
) -> None:
    listed = subprocess.run(
        [UV, "python", "list", "--only-installed", "--output-format=json"],
        check=True,
        capture_output=True,
    )
    others = [
        python["path"]
        for python in json.loads(listed.stdout)
        if (3, 12) <= tuple(map(int, python["version"].split(".")[:2]))
        and not python["version"].startswith("{}.{}.".format(*sys.version_info))
    ]
    if not others:
        pytest.skip("only one version of Python is installed")
    version = "{sys.version_info[1]}"
    installed(make_package(tmp_path / "package", answer=version))
    # Only the launcher can run there: the compiled dependencies are for our version.
    paths = [str(SOURCES), *(path for path in sys.path if "site-packages" in path)]
    code = f"import sys; sys.path += {paths}; import ppi_launcher; ppi_launcher.main()"
    assert use(server, "words", others[0], "-c", code) == str(sys.version_info[1])


def test_the_launcher_imports_only_the_standard_library() -> None:
    code = (
        "import sys; before = set(sys.modules); import ppi_launcher._install; "
        "new = {name.partition('.')[0] for name in set(sys.modules) - before}; "
        "print(new - sys.stdlib_module_names)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert result.stdout == b"{'ppi_launcher'}\n"


async def test_the_sdk_loads_entry_points(tmp_path: Path) -> None:
    good = EntryPoint("good", "wheels:write_wheel", "ppi.extensions")
    bad = EntryPoint("bad", "missing_module:extension", "ppi.extensions")
    errors: list[ExtensionError] = []
    async with await create_agent_session(
        extensions=[bad, good], on_extension_error=errors.append
    ):
        pass
    assert [error.extension for error in errors] == ["bad", "good"]
    assert "No module named 'missing_module'" in str(errors[0])
    assert "write_wheel() missing" in str(errors[1])
