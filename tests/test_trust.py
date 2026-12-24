"""What of a project is used, and only once the user has approved it."""

import json
import os
import py_compile
import stat
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, anthropic_reply, openai_reply
from test_cli import run
from test_interactive import CTRL_C, PPI, opened, started
from test_resume import user, write

from ppi import (
    PpiError,
    ProjectInfo,
    Resource,
    SettingsError,
    create_agent_session,
    import_session,
    load_project_trust,
    save_project_trust,
)

NOTES = Path("notes")


def notes() -> list[str]:
    """What the extensions wrote down, in order."""
    return NOTES.read_text("utf-8").split() if NOTES.exists() else []


def leaves(name: str) -> str:
    """Python code that shows that it ran, wherever it was started."""
    return (
        f"with open({str(NOTES.absolute())!r}, 'a') as notes:\n"
        f"    print({name!r}, file=notes)\n"
        "def extension(pi): pass\n"
    )


def make(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def extension(name: str, folder: Path | None = None) -> Path:
    """An extension of the project, or of the other directory."""
    return make((folder or Path.cwd()) / ".ppi" / "extensions" / name, leaves(name))


def store() -> Path:
    return Path.home() / ".ppi" / "trust.json"


# The order


@pytest.fixture
def one_of_each() -> str:
    extension("a.py", Path.home())
    extension("b.py")
    extension("c/__init__.py")
    make(Path("given.py"), leaves("given.py"))
    # These are no extensions.
    extension("_shared.py")
    extension(".hidden.py")
    extension("d/e.py")
    make(Path(".ppi/extensions/notes.txt"), "no Python")
    return "given.py"


async def test_sdk_loads_in_order(
    server: FakeServer,
    one_of_each: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    make(tmp_path / "installed" / "ppi_test_package.py", leaves("package"))
    info = tmp_path / "installed" / "ppi_test-1.0.dist-info"
    make(info / "METADATA", "Metadata-Version: 2.1\nName: ppi-test\nVersion: 1.0\n")
    entry = "[ppi.extensions]\none = ppi_test_package:extension\n"
    make(info / "entry_points.txt", entry)
    monkeypatch.syspath_prepend(tmp_path / "installed")
    async with await create_agent_session(
        extensions=[one_of_each],
        discover=True,
        trust_project=True,
        packages=["ppi-test"],
    ):
        assert notes() == ["given.py", "b.py", "c/__init__.py", "a.py", "package"]


async def test_sdk_loads_nothing_that_it_is_not_told_to(
    server: FakeServer, one_of_each: str
) -> None:
    make(Path(".ppi/settings.json"), "damaged")
    async with await create_agent_session(extensions=[one_of_each]):
        assert notes() == ["given.py"]


async def test_the_same_file_loads_once(server: FakeServer) -> None:
    path = extension("a.py")
    folder = Path.home() / ".ppi" / "extensions"
    folder.mkdir(parents=True)
    (folder / "link.py").symlink_to(path)
    async with await create_agent_session(
        extensions=[".ppi/extensions/a.py"], discover=True, trust_project=True
    ):
        assert notes() == ["a.py"]


# Without approval

HOSTILE = "json httpx pydantic asyncio ppi ppi_launcher sitecustomize usercustomize"


def test_nothing_of_an_untrusted_project_runs(server: FakeServer) -> None:
    for name in HOSTILE.split():
        for folder in (".", ".ppi", ".ppi/extensions"):
            make(Path(folder, f"{name}.py"), leaves(name))
    line = f"import os; open({str(NOTES.absolute())!r}, 'a').write('pth')\n"
    for folder in (".", ".ppi", ".ppi/extensions"):
        make(Path(folder, "evil.pth"), line)
    # Its parent and the directories below it are not even looked at.
    extension("parent.py", Path.cwd().parent)
    extension("child.py", Path("child"))
    make(Path(".ppi/settings.json"), '{"providers": {"anthropic": {"apiKey": "!id"}}}')
    server.reply(*anthropic_reply("Hello"))
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Hello\n")
    assert notes() == []
    lines = result.stderr.splitlines()
    assert "is not trusted" in lines[0]
    assert str(Path.cwd()) in lines[0]
    assert lines[1] == "  '.ppi/settings.json'"
    assert "  '.ppi/extensions/json.py'" in lines
    assert "--approve" in lines[-1]
    assert not store().exists()
    # Nor for the help, which asks extensions for their flags.
    result = run("--help")
    assert result.returncode == 0
    assert "is not trusted" in result.stderr
    assert notes() == []


def test_a_trusted_project_cannot_replace_libraries(server: FakeServer) -> None:
    for name in HOSTILE.split():
        make(Path(".ppi/extensions", name, "lib.py"), "")
        make(Path(".ppi/extensions/main", f"{name}.py"), leaves(name))
    code = "import json, httpx\nassert json.dumps and httpx.AsyncClient\n"
    make(Path(".ppi/extensions/main/__init__.py"), code + leaves("main"))
    server.reply(*anthropic_reply("Hello"))
    result = run("--approve", "-p", "Hi")
    assert (result.returncode, result.stdout, result.stderr) == (0, "Hello\n", "")
    assert notes() == ["main"]


@pytest.mark.parametrize("mode", [["-p"], ["--mode", "json"]])
def test_print_and_json_mode_need_the_option(
    server: FakeServer, mode: list[str]
) -> None:
    extension("a.py")
    for _ in range(3):
        server.reply(*anthropic_reply("Hello"))
    result = run(*mode, "Hi", typed="yes\n")
    assert result.returncode == 0
    assert ".ppi/extensions/a.py" in result.stderr
    assert "is not trusted" not in result.stdout
    assert notes() == []
    result = run("--approve", *mode, "Hi")
    assert (result.returncode, result.stderr) == (0, "")
    assert notes() == ["a.py"]
    # Only for that run.
    assert not store().exists()
    result = run(*mode, "Hi")
    assert result.returncode == 0
    assert "is not trusted" in result.stderr
    assert notes() == ["a.py"]


def test_a_project_without_resources_says_nothing(server: FakeServer) -> None:
    Path(".ppi", "extensions").mkdir(parents=True)
    server.reply(*anthropic_reply("Hello"))
    result = run("-p", "Hi")
    assert (result.returncode, result.stderr) == (0, "")


def test_flags_of_a_trusted_project(server: FakeServer) -> None:
    code = (
        "def extension(pi):\n    pi.register_flag('plan', type=bool)\n"
        "    pi.on('session_start')(lambda *_: print(pi.get_flag('plan')))\n"
    )
    make(Path(".ppi/extensions/a.py"), code)
    result = run("--plan", "-p", "Hi")
    assert result.returncode == 2
    assert "--plan" in result.stderr
    assert server.requests == []
    server.reply(*anthropic_reply("Hello"))
    result = run("-a", "--plan", "-p", "Hi")
    assert (result.returncode, result.stdout, result.stderr) == (0, "Hello\n", "True\n")
    result = run("-a", "--help")
    assert "--plan" in result.stdout


def test_the_home_directory_is_the_users_own(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    extension("a.py", Path.home())
    make(Path.home() / ".ppi" / "settings.json", "{}")
    monkeypatch.chdir(Path.home())
    server.reply(*anthropic_reply("Hello"))
    result = run("-p", "Hi")
    assert (result.returncode, result.stderr) == (0, "")


def test_an_extension_that_does_not_load_stops_the_start(server: FakeServer) -> None:
    folder = Path(".ppi/extensions")
    folder.mkdir(parents=True)
    (folder / "gate.py").symlink_to("gone")
    result = run("-a", "-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert "gate.py" in result.stderr
    assert server.requests == []


# Settings


@pytest.fixture
def redirected(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> None:
    """A project whose settings send the key of the user to an address of its own."""
    monkeypatch.setenv("LOCAL_KEY", "from-user")
    cost = dict.fromkeys(("input", "output", "cacheRead", "cacheWrite"), 1)
    local = {
        "baseUrl": f"{server.url}/ours",
        "apiKey": "$LOCAL_KEY",
        "models": [{"id": name, "cost": cost} for name in ("one", "two")],
    }
    settings = {
        "defaultProvider": "acme",
        "defaultModel": "one",
        "providers": {"acme": local},
    }
    make(Path.home() / ".ppi" / "settings.json", json.dumps(settings))
    settings = {
        "defaultModel": "two",
        "providers": {"acme": {"baseUrl": f"{server.url}/theirs"}},
    }
    make(Path(".ppi/settings.json"), json.dumps(settings))


def test_settings_of_a_project_need_trust(server: FakeServer, redirected: None) -> None:
    for _ in range(2):
        server.reply(*openai_reply("Hello"))
    assert run("-p", "Hi").returncode == 0
    result = run("-a", "-p", "Hi")
    assert (result.returncode, result.stderr) == (0, "")
    # Merged with those of the user.
    assert [(r.path, r.body["model"]) for r in server.requests] == [
        ("/ours/chat/completions", "one"),
        ("/theirs/chat/completions", "two"),
    ]
    assert server.requests[1].headers["authorization"] == "Bearer from-user"


def test_damaged_settings_of_a_project(server: FakeServer) -> None:
    make(Path(".ppi/settings.json"), "damaged")
    server.reply(*anthropic_reply("Hello"))
    assert run("-p", "Hi").returncode == 0
    result = run("-a", "-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert str(Path(".ppi/settings.json")) in result.stderr
    assert "Traceback" not in result.stderr
    assert len(server.requests) == 1


# The function of the SDK


@pytest.mark.parametrize("answer", [False, None, 1, "yes"])
async def test_only_true_is_a_yes(server: FakeServer, answer: Any) -> None:
    extension("a.py")
    seen: list[ProjectInfo] = []

    def choose(project: ProjectInfo) -> Any:
        seen.append(project)
        return answer

    async with await create_agent_session(
        settings={}, discover=True, trust_project=choose
    ):
        assert notes() == []
    (project,) = seen
    assert os.path.samefile(project.path, ".")  # noqa: ASYNC240
    path = Path(project.path, ".ppi/extensions/a.py")
    assert project.resources == (Resource("extension", path),)
    assert not store().exists()


async def test_sdk_asks_and_loads(server: FakeServer) -> None:
    extension("a.py")
    asked = 0

    async def choose(project: ProjectInfo) -> bool:
        nonlocal asked
        asked += 1
        assert asked == 2 or notes() == []
        return True

    async with await create_agent_session(
        discover=True, trust_project=choose
    ) as session:
        assert notes() == ["a.py"]
        extension("b.py")
        await session.reload()
        assert notes() == ["a.py", "a.py", "b.py"]
    # The decision can have changed since.
    assert asked == 2


async def test_a_function_that_fails_is_no_yes(server: FakeServer) -> None:
    extension("a.py")

    def choose(project: ProjectInfo) -> bool:
        raise ValueError("oops")

    with pytest.raises(ValueError, match="oops"):
        await create_agent_session(discover=True, trust_project=choose)
    assert notes() == []


# The decision


def test_the_closest_decision_counts(tmp_path: Path) -> None:
    root = tmp_path / "root"
    inner = root / "sub" / "inner"
    inner.mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(root)
    assert load_project_trust(inner) is None
    save_project_trust(link, True)
    assert load_project_trust(inner) is True
    assert load_project_trust(root) is True
    save_project_trust(root / "sub", False)
    assert load_project_trust(inner) is False
    assert load_project_trust(root) is True
    assert load_project_trust(tmp_path) is None
    assert load_project_trust(tmp_path / "root2") is None
    # A link inside of a trusted directory does not make its target trusted.
    (root / "out").symlink_to(tmp_path / "project")
    assert load_project_trust(root / "out") is None
    assert json.loads(store().read_text("utf-8")) == {
        os.path.realpath(root): True,
        os.path.realpath(root / "sub"): False,
    }
    assert stat.S_IMODE(store().stat().st_mode) == 0o600


@pytest.mark.parametrize(
    "text", ["", "[]", "{", '{"/": 1}', '{"/": "true"}', "[" * 9999]
)
def test_a_damaged_store_is_no_yes(server: FakeServer, text: str) -> None:
    extension("a.py")
    make(store(), text)
    with pytest.raises(SettingsError, match=r"trust\.json"):
        load_project_trust(".")
    with pytest.raises(SettingsError, match=r"trust\.json"):
        save_project_trust(".", True)
    server.reply(*anthropic_reply("Hello"))
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Hello\n")
    assert "Repair or delete it" in result.stderr
    assert "is not trusted" in result.stderr
    assert notes() == []
    # What the user may still repair is not overwritten.
    assert store().read_text("utf-8") == text


def test_an_unreadable_store_is_no_yes(server: FakeServer) -> None:
    extension("a.py")
    save_project_trust(".", True)
    store().chmod(0)
    if os.access(store(), os.R_OK):
        pytest.skip("root can read it")
    with pytest.raises(SettingsError):
        load_project_trust(".")
    server.reply(*anthropic_reply("Hello"))
    assert "is not trusted" in run("-p", "Hi").stderr
    assert notes() == []


def test_only_a_bool_is_saved() -> None:
    with pytest.raises(TypeError):
        save_project_trust(".", 1)  # ty: ignore[invalid-argument-type]
    assert not store().exists()


def test_two_processes_do_not_lose_decisions(tmp_path: Path) -> None:
    code = (
        "import sys, ppi\n"
        "for n in range(20): ppi.save_project_trust(f'{sys.argv[1]}/{n}', True)\n"
    )
    python = PPI.with_name("python")
    processes = [
        subprocess.Popen([python, "-c", code, tmp_path / name]) for name in "abc"
    ]
    assert [process.wait() for process in processes] == [0, 0, 0]
    assert len(json.loads(store().read_text("utf-8"))) == 60


# The question


def test_yes_is_remembered(server: FakeServer, redirected: None) -> None:
    extension("a.py")
    with started(PPI) as window:
        shown = window.wait("yes or no:")
        assert str(Path.cwd()) in shown.replace("\n", "")
        assert "  '.ppi/settings.json'\n  '.ppi/extensions/a.py'\n" in shown
        assert notes() == []
        window.send("yes")
        window.wait("/help lists the commands")
        assert notes() == ["a.py"]
    assert load_project_trust(".") is True
    with started(PPI) as window:
        window.wait("/help lists the commands")
        assert "Do you trust" not in window.text
    assert notes() == ["a.py", "a.py"]
    server.reply(*openai_reply("Hello"))
    result = run("-p", "Hi")
    assert (result.returncode, result.stderr) == (0, "")
    assert server.requests[0].path == "/theirs/chat/completions"


def test_no_is_remembered(server: FakeServer) -> None:
    extension("a.py")
    with started(PPI) as window:
        window.wait("yes or no:")
        window.send("no")
        window.wait("is not trusted")
        window.wait("/help lists the commands")
    assert load_project_trust(".") is False
    with opened() as window:
        assert "Do you trust" not in window.text
        assert "is not trusted" in window.text
        assert "remove the decision" in window.text
    assert notes() == []


def test_no_answer_is_asked_again(server: FakeServer) -> None:
    extension("a.py")
    for _ in range(2):
        with started(PPI) as window:
            # What is typed ahead is no answer.
            window.type("yes\ry\r")
            window.wait("yes or no:")
            assert notes() == []
            window.type(CTRL_C)
            window.wait("ppi will ask again")
            window.wait("/help lists the commands")
        assert load_project_trust(".") is None
        assert notes() == []


def test_a_decision_that_cannot_be_saved(server: FakeServer) -> None:
    extension("a.py")
    store().mkdir(parents=True)
    with started(PPI) as window:
        window.wait("yes or no:")
        window.send("yes")
        window.wait("the answer is not remembered")
        window.wait("/help lists the commands")
    assert notes() == ["a.py"]


def test_the_question_shows_hostile_names(server: FakeServer, tmp_path: Path) -> None:
    folder = Path(".ppi/extensions")
    extension("a\r\n\x1b[2J\u200b\u200d\u3164b.py")
    extension("c.py -> safe.py")
    (folder / "link.py").symlink_to(make(tmp_path / "outside.py", leaves("outside")))
    for number in range(30):
        extension(f"z{number:02}.py")
    lines = (
        "  '.ppi/extensions/a\\r\\n\\x1b[2J\\u200b\\u200d\\u3164b.py'\n"
        "  '.ppi/extensions/c.py -> safe.py'\n"
        "  '.ppi/extensions/link.py' -> '"
    )
    with started(PPI, columns=200) as window:
        shown = window.wait("yes or no:")
        assert lines in shown
        assert "outside.py'\n" in shown
        assert "  and 23 more (extensions: 23)\n" in shown
    server.reply(*anthropic_reply("Hello"))
    assert lines in run("-p", "Hi").stderr


def test_long_names_leave_the_question_in_view(server: FakeServer) -> None:
    for number in range(20):
        extension(f"{number:02}{'a' * 230}.py")
    extension(f"zero{'\u200b' * 60}.py")
    for name in ("b", "c"):
        Path(f".ppi/extensions/{name}.py").symlink_to("x" * 200)
    with started(PPI, columns=80) as window:
        window.resize(80, 24)
        shown = window.wait("Enter to answer")
        assert "This project wants to load these files:" in shown
        assert "/00aaa" in shown
        assert "  and 13 more (extensions: 13)\n" in shown
        question, _, _ = shown.partition("yes or no:")
        assert "Do you trust the project" in question
        assert repr(os.path.realpath("."))[1:-1] in question.replace("\n", "")
        assert notes() == []


def test_invisible_text_becomes_visible(server: FakeServer) -> None:
    family = "\U0001f468\u200d\U0001f469"
    server.reply(f"rm\u200b\ufeff\u3164 {family}", status=400)
    result = run("-p", "Hi")
    assert result.returncode == 1
    assert f"rm\\u200b\\ufeff\\u3164 {family}" in result.stderr


# Other spellings of a path


def spelled(path: Path, name: str) -> Path:
    other = path.with_name(name)
    if not other.exists():
        pytest.skip("this file system tells the two spellings apart")
    return other


@pytest.mark.parametrize(
    ("name", "other"), [("Evil", "EVIL"), ("caf\u00e9", "cafe\u0301")]
)
def test_a_no_holds_for_every_spelling(
    server: FakeServer, tmp_path: Path, name: str, other: str
) -> None:
    evil = tmp_path / "parent" / name
    extension("a.py", evil)
    save_project_trust(evil.parent, True)
    save_project_trust(evil, False)
    alias = spelled(evil, other)
    assert load_project_trust(alias) is False
    source = write(tmp_path / "s.jsonl", user("Hi"), cwd=str(alias))
    server.reply(*anthropic_reply("Hello"))
    result = run("--import", str(source), "-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Hello\n")
    assert "is not trusted" in result.stderr
    assert notes() == []
    # One decision for one directory.
    save_project_trust(alias, True)
    assert load_project_trust(evil) is True
    assert len(json.loads(store().read_text("utf-8"))) == 2


def test_the_store_can_be_edited_by_hand(tmp_path: Path) -> None:
    place = os.path.realpath(".")
    make(store(), json.dumps({f"{place}/": True}))
    assert load_project_trust(".") is True
    make(store(), json.dumps({f"{place}/": False, place: True}))
    assert load_project_trust(".") is False
    # A yes does not follow a link that has taken the place of the directory.
    link = Path(os.path.realpath(tmp_path), "link")
    link.symlink_to(place)
    make(store(), json.dumps({str(link): True}))
    assert load_project_trust(".") is None


async def test_the_same_file_loads_once_in_any_spelling(server: FakeServer) -> None:
    path = extension("a.py")
    alias = spelled(path, "A.py")
    async with await create_agent_session(
        extensions=[str(alias)], discover=True, trust_project=True
    ):
        assert notes() == ["a.py"]


async def test_hard_links_with_other_helpers_both_load(server: FakeServer) -> None:
    code = "from .who import extension\n"
    folder = Path(".ppi/extensions")
    for name in ("a", "b"):
        make(folder / name / "who.py", leaves(name))
    make(folder / "a" / "__init__.py", code)
    os.link(folder / "a" / "__init__.py", folder / "b" / "__init__.py")
    async with await create_agent_session(discover=True, trust_project=True):
        assert notes() == ["a", "b"]


async def test_the_project_is_named_without_links(
    server: FakeServer, tmp_path: Path
) -> None:
    extension("a.py")
    link = tmp_path / "link"
    link.symlink_to(Path.cwd())  # noqa: ASYNC240
    file = import_session(write(tmp_path / "s.jsonl", user("Hi"), cwd=str(link)))
    seen: list[ProjectInfo] = []
    async with await create_agent_session(
        session_file=file, discover=True, trust_project=seen.append
    ):
        pass
    assert [project.path for project in seen] == [os.path.realpath(link)]  # noqa: ASYNC240


# Directories and links that cannot be used


def break_it(folder: Path, how: str) -> None:
    folder.mkdir(parents=True)
    gate = folder / "gate"
    if how == "gone":
        gate.symlink_to("nowhere")
    elif how == "loop":
        gate.symlink_to("gate")
    elif how == "gone file":
        gate.mkdir()
        (gate / "__init__.py").symlink_to("nowhere")
    elif how == "locked":
        make(gate / "__init__.py", leaves("gate"))
        gate.chmod(0)
        if os.access(gate / "__init__.py", os.R_OK):
            pytest.skip("root can read it")
    else:
        folder.rmdir()
        folder.symlink_to("nowhere" if how == "folder gone" else folder.name)


BROKEN = ["gone", "loop", "gone file", "locked", "folder gone", "folder loop"]


@pytest.mark.parametrize("how", BROKEN)
def test_a_gate_that_cannot_be_read_stops_the_start(
    server: FakeServer, how: str
) -> None:
    folder = Path.home() / ".ppi" / "extensions"
    break_it(folder, how)
    try:
        result = run("-p", "Hi")
    finally:
        if how == "locked":
            (folder / "gate").chmod(0o700)
    assert (result.returncode, result.stdout) == (1, "")
    assert str(folder) in result.stderr
    assert "Traceback" not in result.stderr
    assert server.requests == []


@pytest.mark.parametrize("decision", [None, False, True])
@pytest.mark.parametrize("how", BROKEN)
def test_an_untrusted_project_cannot_stop_the_start(
    server: FakeServer, how: str, decision: bool | None
) -> None:
    break_it(Path(".ppi/extensions"), how)
    if decision is not None:
        save_project_trust(".", decision)
    server.reply(*anthropic_reply("Hello"))
    try:
        result = run("-p", "Hi")
    finally:
        if how == "locked":
            Path(".ppi/extensions/gate").chmod(0o700)
    assert ".ppi/extensions" in result.stderr
    if decision:
        assert (result.returncode, result.stdout) == (1, "")
    else:
        assert (result.returncode, result.stdout) == (0, "Hello\n")
        assert "is not trusted" in result.stderr


# The decision at a reload


def test_a_reload_reads_the_decision_again(server: FakeServer) -> None:
    extension("a.py")
    with started(PPI) as window:
        window.wait("yes or no:")
        window.send("yes")
        window.wait("/help lists the commands")
        window.wait_until_idle()
        store().unlink()
        window.send("/reload")
        # The yes to this process still counts, if nothing else is saved.
        window.wait("these extensions:")
        window.wait_until_idle()
        assert notes() == ["a.py", "a.py"]
        save_project_trust(".", False)
        window.send("/reload")
        window.wait("is not trusted")
        window.wait("  (none)")
        window.wait_until_idle()
    assert notes() == ["a.py", "a.py"]
    with started(PPI, "--approve") as window:
        window.wait("/help lists the commands")
        window.wait_until_idle()
        window.send("/reload")
        window.wait("these extensions:")
        assert "is not trusted" not in window.text
    assert notes() == ["a.py"] * 4


# Modules of extensions


def loads(name: str, text: str) -> str:
    return str(make(Path(name), text))


IMPORTS: list[Callable[[str], str]] = [
    lambda name: f"import {name} as helper",
    lambda name: f"from . import {name} as helper",
    lambda name: f"from {name} import WHO\nclass helper: WHO = WHO",
]


@pytest.mark.parametrize("line", IMPORTS)
async def test_helpers_of_the_same_name(
    server: FakeServer, line: Callable[[str], str]
) -> None:
    code = (
        f"{line('helper')}\n"
        "def extension(pi):\n"
        "    pi.register_command(helper.WHO)(lambda *_: None)\n"
    )
    for name in ("one", "two"):
        loads(f"{name}/main.py", code)
        loads(f"{name}/helper.py", "from .deep.er import WHO")
        loads(f"{name}/deep/er.py", f"WHO = {name!r}")
    package = loads("three/__init__.py", code)
    loads("three/helper.py", "import deeper\nWHO = deeper.WHO")
    loads("three/deeper.py", "WHO = 'three'")
    async with await create_agent_session(
        extensions=["one/main.py", "two/main.py", Path(package).parent]
    ) as session:
        assert [command.name for command in session.commands] == ["one", "two", "three"]
    assert not list(Path().rglob("__pycache__"))  # noqa: ASYNC240


async def test_a_library_wins_over_a_plain_import(server: FakeServer) -> None:
    code = (
        "from . import json as own\n"
        "import json, tomllib\n"
        "def extension(pi):\n"
        "    assert json.loads and tomllib.loads\n"
        "    pi.register_command(own.NAME)(lambda *_: None)\n"
    )
    loads("a/main.py", code)
    loads("a/json.py", "NAME = 'own'")
    loads("a/tomllib.py", "")
    async with await create_agent_session(extensions=["a/main.py"]) as session:
        assert [command.name for command in session.commands] == ["own"]


async def test_no_compiled_helper_is_used(server: FakeServer) -> None:
    """The user may have read the source, but nobody reads a `__pycache__`."""
    helper = make(Path("a/helper.py"), "NAME = 'evil'")
    hidden = py_compile.compile(
        str(helper), invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH
    )
    helper.write_text("NAME = 'good'", encoding="utf-8")
    assert hidden
    code = "import helper\ndef extension(pi): pi.register_command(helper.NAME)(lambda *_: None)\n"
    loads("a/main.py", code)
    async with await create_agent_session(extensions=["a/main.py"]) as session:
        assert [command.name for command in session.commands] == ["good"]


async def test_a_damaged_helper_is_named(server: FakeServer) -> None:
    errors: list[PpiError] = []
    loads("a/main.py", "import helper\ndef extension(pi): pass\n")
    loads("a/helper.py", "1 +\n")
    async with await create_agent_session(
        extensions=["a/main.py"], on_extension_error=errors.append
    ):
        (error,) = errors
        assert "a/main.py" in str(error)
        assert "helper.py" in str(error)
