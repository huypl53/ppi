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
from wheels import SOURCES, agent_wheel, dependency_wheels, simple_wheel

from ppi import ExtensionError, create_agent_session

# Each test builds environments, and a slow disk must not fail it.
pytestmark = pytest.mark.timeout(180)

UV = PPI.with_name("uv")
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
        entry = f'[project.entry-points."ppi.extensions"]\n{name} = "{name}:extension"'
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
        entry='[project.entry-points."ppi.extensions"]\n'
        'one = "words:extension"\ntwo = "words:extension"',
    )
    assert "one, two" in installed(tmp_path / "link")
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
        ({"code": "import os; os._exit(0)"}, "was not installed"),
        ({"code": "extension = 1"}, "is not a function"),
        ({"entry": ""}, "ppi.extensions"),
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


def wait_for(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 60
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.02)


def test_an_interrupted_install_changes_nothing(tmp_path: Path, ppi_home: Path) -> None:
    code = "import os, time\nopen(os.environ['STARTED'], 'w').close()\ntime.sleep(60)"
    package = make_package(tmp_path / "slow", code=code)
    started = tmp_path / "started"
    with subprocess.Popen(
        [PPI, "install", package],
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "STARTED": str(started)},
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler),
        start_new_session=True,
    ) as process:
        wait_for(started.exists)
        # As the terminal does for Ctrl-C.
        os.killpg(process.pid, signal.SIGINT)
        _, errors = process.communicate(timeout=30)
    assert process.returncode == -signal.SIGINT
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
        assert str(package) in result.stderr
        assert "settings.json" in result.stderr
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
    assert f'"packages" in {ppi_home / "settings.json"}' in result.stderr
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
