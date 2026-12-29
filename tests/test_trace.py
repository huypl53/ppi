"""The built-in extension `trace`: who gets a session, what the page is told, and when it ends."""

import http.client
import json
import os
import re
import signal
import subprocess
import sys
import webbrowser
from contextlib import closing
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from zipfile import ZipFile

import pytest
from fake_server import FakeServer, anthropic_reply, anthropic_tools
from test_audit import broken_gate
from test_builtin import entries, put, settings
from test_cli import PPI, run
from test_extension_ui import User
from test_packages import UV
from test_resume import answer, call, result, text, user, write

from ppi import AgentSession, PpiError, create_agent_session, fork_session

NAME = "builtin:trace"
ROOT = Path(__file__).parent.parent
WORKS = ("bash", {"command": "echo it-worked"})
FAILS = ("bash", {"command": "echo it-failed; exit 3"})


class Browser:
    """Writes down what it is asked to open."""

    def __init__(self) -> None:
        self.opened: list[str] = []

    def open(self, url: str) -> bool:
        self.opened.append(url)
        return True


@pytest.fixture(autouse=True)
def browser(monkeypatch: pytest.MonkeyPatch) -> Browser:
    browser = Browser()
    monkeypatch.setattr(webbrowser, "get", lambda: browser)
    return browser


def get(address: str, name: str = "", **headers: str) -> tuple[int, bytes]:
    url = urlsplit(address)
    connection = http.client.HTTPConnection(url.netloc, timeout=10)
    try:
        connection.request("GET", url.path + name, headers=headers)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def trace_of(address: str) -> Any:
    status, body = get(address, "session")
    assert status == 200, body
    return json.loads(body)


def said(trace: Any) -> list[str]:
    """The first text of each event."""
    texts = [event["blocks"][:1] for event in trace["events"]]
    return [block.get("text", block["type"]) for [block] in filter(None, texts)]


def is_open(address: str) -> bool:
    try:
        get(address)
    except ConnectionRefusedError:
        return False
    return True


async def address_of(session: AgentSession, ui: User, arguments: str = "") -> str:
    await session.prompt(f"/trace {arguments}".strip())
    kind, message = ui.seen[-1]
    found = re.fullmatch(r"The session is at (http://127\.0\.0\.1:\d+/.{22}/)", message)
    assert kind == "info"
    assert found, message
    return found[1]


# In a conversation


async def test_the_page_gets_what_the_session_has(
    server: FakeServer, browser: Browser
) -> None:
    server.reply(*anthropic_tools(WORKS, FAILS))
    server.reply(*anthropic_reply("Done"))
    server.reply("Overloaded", status=529, content_type="text/plain")
    server.reply(*anthropic_reply("Later"))
    ui = User()
    async with await create_agent_session(extensions=[NAME], ui=ui) as session:
        await session.prompt("Go")
        file = session.session_file
        assert file
        before = file.read_bytes()
        address = await address_of(session, ui)
        trace = trace_of(address)
        assert browser.opened == [address]

        saved = [e["message"] for e in entries(file) if e["type"] == "message"]
        results = [m for m in saved if m["role"] == "toolResult"]
        calls = [
            block
            for event in trace["events"]
            for block in event["blocks"]
            if block["type"] == "toolCall"
        ]
        assert [c["result"]["content"] for c in calls] == [
            r["content"] for r in results
        ]
        assert "it-worked" in calls[0]["result"]["content"][0]["text"]
        assert [c["result"]["isError"] for c in calls] == [False, True]
        assert all("durationMs" in c["result"] for c in calls)

        await session.prompt("Again")
        assert await address_of(session, ui) == address
        trace = trace_of(address)
        start = said(trace).index("Again")
        tail = trace["events"][start - len(trace["events"]) :]
        failed = next(e for e in tail if e.get("stopReason") == "error")
        assert "529" in failed["error"]
        assert said(trace)[-3:] == [
            f"The model no longer gets {failed['id']}",
            "The request was sent again: attempt 1, cause: failed",
            "Later",
        ]
        assert trace["usage"]["output"] == session.usage["output"]
        assert trace["usage"]["cost"] == pytest.approx(session.usage["cost"]["total"])
        assert file.read_bytes().startswith(before)
        assert "trace" not in file.read_bytes()[len(before) :].decode()
    assert not is_open(address)


async def test_only_who_has_the_address_gets_anything(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Secret"))
    ui = User()
    async with await create_agent_session(extensions=[NAME], ui=ui) as session:
        await session.prompt("Go")
        address = await address_of(session, ui)
        root = address.rsplit("/", 2)[0]
        assert b"Secret" in get(address, "session")[1]
        assert get(address, "session", Host="localhost:1")[0] == 200
        for host in ("evil.example", "127.0.0.1.evil.example", "localhost@evil", ""):
            assert get(address, "session", Host=host) == (404, b""), host
        for path in ("/", "/session", "/x/session", "/index.html", "//session"):
            assert get(root + path) == (404, b""), path
        for name in ("../server.py", "..", "%2e%2e/server.py", "/etc/passwd", "x"):
            assert get(address, name) == (404, b""), name


async def test_the_page_needs_only_what_its_policy_allows(server: FakeServer) -> None:
    """A browser refuses scripts and styles in the page itself, and other hosts."""
    server.reply(*anthropic_reply("Hello"))
    ui = User()
    async with await create_agent_session(extensions=[NAME], ui=ui) as session:
        await session.prompt("Go")
        address = await address_of(session, ui)
        page = get(address)[1].decode()
        assert not re.search(r"<script[^>]*>[^<]|<style|\son\w+=|\sstyle=", page)
        wanted, seen = re.findall(r'(?:src|href)="([^":]+)"', page), set()
        while wanted:
            seen.add(name := wanted.pop())
            status, body = get(address, name)
            assert (status, bool(body)) == (200, True), name
            wanted += set(re.findall(r"from '\./(.+?)'", body.decode())) - seen
        files = (ROOT / "src/ppi/_builtin/trace/page").iterdir()
        assert seen == {file.name for file in files} - {"index.html"}


async def test_only_a_changed_session_is_sent_again(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The page asks every second, with the name of the state that it shows."""

    def ask(tag: str) -> tuple[int, str, bytes]:
        url = urlsplit(address)
        connection = http.client.HTTPConnection(url.netloc, timeout=10)
        with closing(connection):
            connection.request(
                "GET", url.path + "session", headers={"If-None-Match": tag}
            )
            response = connection.getresponse()
            return response.status, response.headers["ETag"], response.read()

    file = write(tmp_path / "a.jsonl", user("One"))
    ui = User()
    async with await create_agent_session(extensions=[NAME], ui=ui) as session:
        address = await address_of(session, ui, str(file))
        status, tag, body = ask("")
        assert (status, said(json.loads(body))) == (200, ["One"])
        with monkeypatch.context() as patch:
            patch.setattr(Path, "read_bytes", lambda path: pytest.fail("It was read"))
            assert ask(tag) == (304, tag, b"")
        known = {"If-None-Match": tag}
        assert get(address, "session", Host="evil.example", **known) == (404, b"")
        assert get(address[:-2] + "/", "session", **known) == (404, b"")

        entry = {"type": "message", "id": "new", "parentId": "e1"}
        line = json.dumps({**entry, **user("Two")}).encode() + b"\n"
        for part, texts in ((line[:-9], ["One"]), (line[-9:], ["One", "Two"])):
            with file.open("ab") as lines:
                lines.write(part)
            before = file.read_bytes()
            status, tag, body = ask(tag)
            trace = json.loads(body)
            assert (status, said(trace), trace["warnings"]) == (200, texts, [])
            assert ask(tag) == (304, tag, b"")
            assert file.read_bytes() == before


async def test_nothing_is_served_before_there_is_a_file(browser: Browser) -> None:
    ui = User()
    async with await create_agent_session(extensions=[NAME], ui=ui) as session:
        await session.prompt("/trace")
        assert session.session_file
        assert not session.session_file.exists()
    async with await create_agent_session(
        extensions=[NAME], ui=ui, persist=False
    ) as session:
        await session.prompt("/trace")
    assert ui.seen == [
        ("info", "Nothing is saved yet. Send a prompt first."),
        (
            "error",
            "This session is not saved, so there is nothing to show. Start ppi "
            "without --no-session.",
        ),
    ]
    assert browser.opened == []


async def test_another_session_has_an_address_of_its_own(
    server: FakeServer, tmp_path: Path
) -> None:
    server.reply(*anthropic_reply("Hello"))
    other = write(tmp_path / "other.jsonl", user("Other"))
    ui = User()
    async with await create_agent_session(extensions=[NAME], ui=ui) as session:
        await session.prompt("Go")
        file = session.session_file
        assert file
        before = file.read_bytes()
        mine = await address_of(session, ui)
        its = await address_of(session, ui, str(other))
        assert (said(trace_of(mine))[-1], said(trace_of(its))) == ("Hello", ["Other"])
        assert await address_of(session, ui, entries(file)[0]["id"][:8]) == mine
        await session.prompt("/trace nothing")
        assert ui.seen[-1][0] == "error"
        assert "No session has the ID nothing" in ui.seen[-1][1]
        assert file.read_bytes() == before


@pytest.mark.parametrize("fails", [False, True])
async def test_a_reload_ends_the_server(server: FakeServer, fails: bool) -> None:
    gate = Path.home() / "gate.py"
    put(gate, "def extension(pi): pi.on('tool_call')(lambda event, ctx: None)")
    server.reply(*anthropic_reply("Hello"))
    ui = User()
    extensions = [NAME, str(gate)]
    async with await create_agent_session(
        extensions=extensions, ui=ui, on_extension_error=broken_gate
    ) as session:
        await session.prompt("Go")
        address = await address_of(session, ui)
        if fails:
            put(gate, "broken(")
            with pytest.raises(PpiError, match="permission gate"):
                await session.reload()
            assert not is_open(address)
            return
        await session.reload()
        assert not is_open(address)
        assert is_open(await address_of(session, ui))


# From the shell


def test_the_shell_serves_a_session_until_ctrl_c(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))
    put(settings(), {"extensions": [NAME]})
    assert run("-p", "Go").returncode == 0
    [file] = Path.home().glob(".ppi/sessions/*/*.jsonl")
    before = file.read_bytes()
    prompt = f"/trace {entries(file)[0]['id'][:8]}"
    # Tests started in the background ignore SIGINT, and ppi would inherit that.
    previous = signal.signal(signal.SIGINT, signal.SIG_DFL)
    try:
        process = subprocess.Popen(
            [PPI, "-p", prompt],
            stdin=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
    finally:
        signal.signal(signal.SIGINT, previous)
    with process:
        assert process.stderr
        line = process.stderr.readline()
        found = re.search(r"http\S+", line)
        assert found, line
        assert said(trace_of(found[0]))[-2:] == ["Go", "Hello"]
        process.send_signal(signal.SIGINT)
        assert process.stderr.read() == ""
    assert process.returncode == -signal.SIGINT
    assert not is_open(found[0])
    assert file.read_bytes() == before
    assert list(Path.home().glob(".ppi/sessions/*/*")) == [file]


def test_the_shell_lists_the_sessions_of_all_directories(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = run("-p", "/trace", "-e", NAME)
    assert (empty.returncode, empty.stderr) == (0, "There is no session yet.\n")
    for number in (1, 2):
        put(tmp_path / f"p{number}" / "x", "")
        monkeypatch.chdir(tmp_path / f"p{number}")
        server.reply(*anthropic_reply("Hello"))
        assert run("-p", f"Prompt\n{number}").returncode == 0
    folder = next(Path.home().glob(".ppi/sessions/*"))
    put(folder / "damaged.jsonl", "damaged")
    os.mkfifo(folder / "pipe.jsonl")
    listed = run("-p", "/trace", "-e", NAME)
    assert (listed.returncode, listed.stdout) == (0, "")
    lines = [line.split("  ") for line in listed.stderr.splitlines()]
    assert [line[2] for line in lines] == ["Prompt 2", "Prompt 1"]
    assert all(f"p{n})" in line[3] for n, line in zip((2, 1), lines, strict=True))


def test_what_cannot_be_served_is_an_error(tmp_path: Path) -> None:
    first = write(tmp_path / "abc.jsonl", user("One"))
    folder = fork_session(first).parent
    for name in ("abc-1", "abc-2"):
        write(folder / f"{name}.jsonl", user("One"), id=name)
    for argument, cause in {
        "abc": "Several sessions have the ID abc",
        "bc-1": "No session has the ID bc-1",
        str(tmp_path / "none.jsonl"): "No such file",
        str(put(tmp_path / "text", "Hello")): "is not a session",
        f"{tmp_path}/": "is not a file",
    }.items():
        result = run("-p", f"/trace {argument}", "-e", NAME)
        assert (result.returncode, result.stdout) == (1, "")
        assert cause in result.stderr


# What the page is told


def traced(path: Path) -> Any:
    """What the page gets for this file."""
    code = (
        "import sys\nfrom pathlib import Path\n"
        "from ppi._builtin.trace.reader import read_trace\n"
        "sys.stdout.buffer.write(read_trace(Path(sys.argv[1])))"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, path], check=True, capture_output=True
    )
    return json.loads(done.stdout)


def test_every_kind_of_audit_entry_is_told(tmp_path: Path) -> None:
    guide = (ROOT / "docs/reference/audit.md").read_text("utf-8")
    rows = re.findall(r"^\| (`[a-z_`, ]+`) \|", guide, re.MULTILINE)
    kinds = [kind for row in rows for kind in re.findall(r"\w+", row)]
    kinds.remove("kind")
    assert "dialog" in kinds
    data: list[dict[str, Any]] = [{"kind": kind} for kind in [*kinds, "unknown"]]
    asked = {"kind": "dialog", "extension": "gate", "title": "Run", "message": "rm x?"}
    data += [
        {**asked, "outcome": "answered", "answer": False},
        {"kind": "dialog", "isTextOmitted": True, "outcome": "answered", "choice": 2},
        {"kind": "run_aborted", "by": "parent"},
        {"kind": "tool_blocked", "extension": "gate", "toolName": "bash"},
    ]
    file = write(
        tmp_path / "a.jsonl",
        *({"type": "custom", "customType": "ppi.audit", "data": d} for d in data),
        {"type": "custom", "customType": "mine", "data": {"kind": "dialog"}},
    )
    trace = traced(file)
    texts = said(trace)
    assert not set(texts) & set(kinds)
    assert texts[len(kinds) :] == [
        "unknown",
        "gate asked: Run rm x? (answered: false)",
        "An extension asked: (the text is left out) (answered: option 2)",
        "The run was stopped by the parent session",
        "gate blocked a call of bash",
        "Data of mine",
    ]
    shown = [event["blocks"][1]["data"] for event in trace["events"]]
    assert shown == [*data, {"kind": "dialog"}]


def test_extension_paths_are_shortened_on_the_folded_line(tmp_path: Path) -> None:
    long_file = (
        "/var/folders/tv/302h3lqn5bj1396jxzt30x0000gn/T/"
        "very_long_extension_directory_name_exceeding_100_chars/my_extension.py"
    )
    assert len(long_file) > 100
    pkg_init = (
        "/var/folders/tv/302h3lqn5bj1396jxzt30x0000gn/T/"
        "another_long_directory_path/my_package/__init__.py"
    )
    same_a = "/first/project/extensions/guard.py"
    same_b = "/second/project/extensions/guard.py"
    data: list[dict[str, Any]] = [
        {"kind": "context_changed", "extension": long_file},
        {"kind": "context_changed", "extension": pkg_init},
        {"kind": "context_changed", "extension": "builtin:todo"},
        {"kind": "context_changed", "extension": "package:name"},
        {"kind": "context_changed", "extension": "package:scope/name"},
        {"kind": "context_changed", "extension": "acme/guard"},
        {"kind": "context_changed"},
        {"kind": "tool_blocked", "extension": same_a, "toolName": "bash"},
        {"kind": "tool_blocked", "extension": same_b, "toolName": "bash"},
        {"kind": "run_aborted", "extension": long_file},
        {"kind": "context_changed", "extension": "~/__init__.py"},
    ]
    file = write(
        tmp_path / "paths.jsonl",
        *({"type": "custom", "customType": "ppi.audit", "data": d} for d in data),
    )
    before = file.read_bytes()
    trace = traced(file)
    assert file.read_bytes() == before
    assert said(trace) == [
        "my_extension.py changed the messages that the model gets",
        "my_package changed the messages that the model gets",
        "builtin:todo changed the messages that the model gets",
        "package:name changed the messages that the model gets",
        "package:scope/name changed the messages that the model gets",
        "acme/guard changed the messages that the model gets",
        "An extension changed the messages that the model gets",
        "guard.py blocked a call of bash",
        "guard.py blocked a call of bash",
        "The run was stopped by my_extension.py",
        "__init__.py changed the messages that the model gets",
    ]
    opened = [event["blocks"][1]["data"] for event in trace["events"]]
    assert opened == data
    assert "302h3lqn5bj1396jxzt30x0000gn" in json.dumps(trace["events"][0])
    assert opened[7]["extension"] != opened[8]["extension"]


def test_one_odd_entry_does_not_take_the_page_away(tmp_path: Path) -> None:
    def refuse(name: str) -> None:
        raise AssertionError(f"{name} is no JSON for a browser")

    call = {"type": "toolCall", "id": "c", "name": "x", "arguments": {"n": 12345}}
    answer = {"role": "assistant", "content": [call], "usage": {"input": 12345}}
    kinds = ("{", "{who.nope}")
    path = write(
        tmp_path / "odd.jsonl",
        {"type": "message", "message": answer},
        *(
            {"type": "custom", "customType": "ppi.audit", "data": {"kind": k}}
            for k in kinds
        ),
    )
    path.write_text(path.read_text().replace("12345", "1e999"))
    trace = json.loads(json.dumps(traced(path)), parse_constant=refuse)
    shown, *others = trace["events"]
    assert shown["blocks"][0]["arguments"] == {"n": "1e999"}
    assert [event["blocks"][0]["text"] for event in others] == [*kinds]


def test_a_result_belongs_to_the_answer_before_it(tmp_path: Path) -> None:
    """IDs can repeat, and a conversation can go on from an earlier entry."""
    file = write(
        tmp_path / "a.jsonl",
        user("Go"),
        answer(call("t"), stop="toolUse"),
        answer(call("t"), stop="toolUse"),
        result("t", text("second")),
        result("t", text("orphan")),
        user("Another way") | {"parentId": "e1"},
        {
            "type": "custom_message",
            "customType": "note",
            "content": "Hidden",
            "display": False,
        },  # fmt: skip
    )
    with file.open("a", encoding="utf-8") as lines:
        lines.write('damaged\n{"type":"message","id":"half')
    trace = traced(file)
    first, second = (event["blocks"][0] for event in trace["events"][1:3])
    assert "result" not in first
    assert second["result"]["content"] == [text("second")]
    ids = [event["id"] for event in trace["events"] if not event.get("inactive")]
    assert ids == ["e1", "e6", "e7"]
    assert trace["events"][-1]["label"] == "From note"
    assert trace["warnings"] == [
        "Line 9 cannot be read.",
        "The result e5 belongs to no call.",
    ]


# Installed, and off


def test_without_the_setting_there_is_no_command(server: FakeServer) -> None:
    server.reply(*anthropic_reply("What?"))
    code = (
        "import asyncio, sys\nfrom ppi import create_agent_session\n"
        "async def main():\n"
        "    async with await create_agent_session(discover=True) as session:\n"
        "        assert session.commands == []\n"
        "        assert not [n for n in sys.modules if 'trace' in n and 'ppi' in n]\n"
        "        assert 'http.server' not in sys.modules\n"
        "asyncio.run(main())"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)
    assert run("-p", "/trace").stdout == "What?\n"


def test_the_wheel_has_the_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("UV_PYTHON", sys.executable)
    subprocess.run(
        [UV, "build", "-q", "--offline", "--wheel", "-o", tmp_path, ROOT], check=True
    )
    [wheel] = tmp_path.glob("*.whl")
    folder = ROOT / "src"
    page = folder.glob("ppi/_builtin/trace/page/*")
    assert {str(f.relative_to(folder)) for f in page} <= {*ZipFile(wheel).namelist()}
