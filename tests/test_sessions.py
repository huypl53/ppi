import asyncio
import json
import os
import re
import shutil
import signal
import stat
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fake_server import (
    Barrier,
    FakeServer,
    anthropic_reply,
    anthropic_tools,
)
from real_pi import FIXTURES, VERSION, run_pi
from test_cli import PPI, run

from ppi import PpiError, SessionFileError, create_agent_session

type Entry = dict[str, Any]


def read(path: Path) -> list[Entry]:
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    return [json.loads(line) for line in text.removesuffix("\n").split("\n")]


def shape(value: object) -> object:
    """The structure of a JSON value, with every scalar replaced by its type."""
    if isinstance(value, dict):
        return {key: shape(item) for key, item in value.items()}
    if isinstance(value, list):
        return [shape(item) for item in value]
    return "number" if isinstance(value, int | float) else type(value).__name__


@pytest.fixture
def sessions(tmp_path: Path) -> Path:
    return tmp_path / "home" / ".ppi" / "sessions"


@pytest.mark.parametrize("fixture", ["text", "tool"])
async def test_conversation_has_the_same_entries_as_in_pi(
    server: FakeServer, tmp_path: Path, fixture: str
) -> None:
    if fixture == "tool":
        notes = tmp_path / "project" / "notes.txt"
        notes.write_text("Buy milk\n", encoding="utf-8")
        server.reply(*anthropic_tools(("read", {"path": "notes.txt"}), first_id=1))
        server.reply(*anthropic_reply("Milk"))
    else:
        server.reply(*anthropic_reply("Hello"))
    server.reply(*anthropic_reply("Again"))
    async with await create_agent_session() as session:
        await session.prompt("Hi")
        await session.prompt("More")
    assert session.session_file
    ours, pis = read(session.session_file), read(FIXTURES / f"{fixture}.jsonl")

    # Pi recorded text.jsonl without tools, and tool.jsonl with two more than ppi has.
    declared = ours[3]["message"].pop("toolsAdded")
    assert [tool["name"] for tool in declared] == ["read", "bash"]
    theirs = pis[3]["message"].pop("toolsAdded", declared)[:2]
    for mine, other in zip(declared, theirs, strict=True):
        assert mine["parameters"] == other["parameters"]

    # Everything pi stores and ppi does not. All of it is optional in pi's types.
    for name in ("docs", "model"):
        del pis[3]["message"]["sections"][name]
    for entry in pis:
        message = entry.get("message", {})
        if message.get("role") == "assistant":
            for name in (
                *("thinkingLevel", "providerThinkingLevel"),
                *("rawStopReason", "durationMs"),
            ):
                del message[name]
            del message["usage"]["cacheWrite1h"]
            del message["usage"]["cost"]["totalFromProvider"]
        elif message.get("role") == "toolResult":
            message["durationMs"] = 0
    assert shape(ours) == shape(pis)

    assert ours[0]["version"] == 3
    assert ours[0]["cwd"] == os.getcwd()
    for mine, theirs in zip(ours[1:3], pis[1:3], strict=True):
        volatile = dict.fromkeys(("id", "parentId", "timestamp"))
        assert mine | volatile == theirs | volatile
    for mine, theirs in zip(ours[4:], pis[4:], strict=True):
        volatile = {"timestamp": 0, "usage": {}}
        if mine["message"]["role"] == "toolResult":
            volatile["durationMs"] = 0
        assert mine["message"] | volatile == theirs["message"] | volatile
    assert ours[-1]["message"]["usage"] == {
        **{"input": 25, "output": 15, "cacheRead": 2, "cacheWrite": 3},
        "totalTokens": 45,
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0},
    }


async def test_entries_form_one_chain_with_pis_identifiers(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session() as session:
        await session.prompt("Hi")
    assert session.session_file
    header, *entries = read(session.session_file)
    ids = [entry["id"] for entry in entries]
    assert [entry["parentId"] for entry in entries] == [None, *ids[:-1]]
    assert len(set(ids)) == len(ids)
    assert all(re.fullmatch("[0-9a-f]{8}", id) for id in ids)
    for entry in (header, *entries):
        assert re.fullmatch(
            r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", entry["timestamp"]
        )


async def test_file_is_private_and_named_like_pis(
    server: FakeServer, sessions: Path, tmp_path: Path
) -> None:
    server.reply(*anthropic_reply("Hello"))
    project = tmp_path / "a:b" / "c\\d"
    project.mkdir(parents=True)
    os.chdir(project)
    async with await create_agent_session() as session:
        await session.prompt("Hi")
        header = read(session.session_file or Path())[0]
        folder = "-".join((*Path(header["cwd"]).parts[1:-2], "a-b", "c-d"))
    name = header["timestamp"].replace(":", "-").replace(".", "-")
    path = sessions / f"--{folder}--" / f"{name}_{header['id']}.jsonl"
    assert session.session_file == path
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    for private in (path.parent, sessions, sessions.parent):
        assert stat.S_IMODE(private.stat().st_mode) == 0o700


async def test_model_is_sent_the_recorded_system_prompt(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session() as session:
        await session.prompt("Hi")
    assert session.session_file
    system = read(session.session_file)[3]["message"]
    sections = system["sections"]
    assert server.requests[0].body["system"] == "\n\n".join(sections.values())
    assert os.getcwd() in sections["cwd"]
    assert "- read: Read file contents\n- bash: " in sections["tools"]
    assert "Use read to examine files" in sections["rules"]
    assert server.requests[0].body["tools"] == [
        {
            "name": tool["name"],
            "description": tool["description"],
            "input_schema": tool["parameters"],
        }
        for tool in system["toolsAdded"]
    ]


async def test_file_appears_with_the_first_message_and_only_grows(
    server: FakeServer, tmp_path: Path
) -> None:
    server.reply(*anthropic_reply("Hello"))
    server.reply("Broken", status=400)
    async with await create_agent_session() as session:
        path = session.session_file
        assert path
        assert list((tmp_path / "home").iterdir()) == []
        await session.prompt("Hi")
        before = path.read_bytes()
        await session.prompt("More")
        after = path.read_bytes()
    assert after.startswith(before)
    failed = read(path)[-1]["message"]
    assert failed["stopReason"] == "error"
    assert "Broken" in failed["errorMessage"]
    assert failed["usage"]["cost"]["total"] == 0
    assert path.read_bytes() == after


def test_killed_run_leaves_the_prompt_on_disk(
    server: FakeServer, sessions: Path
) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    with subprocess.Popen([PPI, "-p", "Hi"], stdout=subprocess.DEVNULL) as process:
        assert barrier.reached.wait(10)
        process.kill()
    assert process.returncode == -signal.SIGKILL
    (path,) = sessions.glob("*/*.jsonl")
    entries = read(path)
    assert [entry["type"] for entry in entries] == [
        *("session", "model_change", "thinking_level_change", "message", "message")
    ]
    assert entries[-1]["message"]["content"] == [{"type": "text", "text": "Hi"}]


async def test_failing_listener_does_not_lose_the_answer(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session() as session:

        def listener(event: object) -> None:
            if len(session.messages) == 3:
                raise ZeroDivisionError

        session.subscribe(listener)
        with pytest.raises(ZeroDivisionError):
            await session.prompt("Hi")
    assert session.session_file
    assert read(session.session_file)[-1]["message"]["role"] == "assistant"


async def test_text_that_is_not_valid_unicode_survives(server: FakeServer) -> None:
    broken = "caf\udce9 \u2028é"
    # Escaped, because half a character cannot be sent as UTF-8.
    server.reply(*(str(p).replace("BAD", "\\ud83d") for p in anthropic_reply("a BAD")))
    server.reply(*anthropic_reply("Fine"))
    async with await create_agent_session() as session:
        await session.prompt(broken)
        await session.prompt("\ud83d\ude00")
        assert session.last_assistant_text == "Fine"
    assert session.session_file
    texts = [
        entry["message"]["content"][0]["text"]
        for entry in read(session.session_file)[4:]
    ]
    assert texts == [broken, "a \ud83d", "\U0001f600", "Fine"]
    # The format itself is what JSON.stringify writes: only the half is escaped.
    assert b'"caf\\udce9 \xe2\x80\xa8\xc3\xa9"' in session.session_file.read_bytes()
    # As in pi, the provider does not get the halves.
    assert [m["content"][0]["text"] for m in server.requests[1].body["messages"]] == [
        *("caf \u2028é", "a ", "\U0001f600")
    ]


def test_command_accepts_and_prints_text_that_is_not_valid_unicode(
    server: FakeServer, sessions: Path
) -> None:
    server.reply(*(str(p).replace("BAD", "\\ud83d") for p in anthropic_reply("a BAD")))
    result = run("-p", "caf\udce9")
    assert (result.returncode, result.stdout, result.stderr) == (0, "a \\ud83d\n", "")
    (path,) = sessions.glob("*/*.jsonl")
    texts = [entry["message"]["content"][0]["text"] for entry in read(path)[4:]]
    assert texts == ["caf\udce9", "a \ud83d"]


async def test_prompt_that_cannot_be_saved_is_not_sent(
    server: FakeServer, tmp_path: Path
) -> None:
    blocker = tmp_path / "home" / ".ppi"
    blocker.write_text("", encoding="utf-8")
    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session() as session:
        with pytest.raises(SessionFileError, match="File exists"):
            await session.prompt("Lost")
        assert server.requests == []
        blocker.unlink()
        await session.prompt("Hi")
    assert session.session_file
    entries = read(session.session_file)
    assert [entry["type"] for entry in entries[1:3]] == [
        *("model_change", "thinking_level_change")
    ]
    assert [entry["message"]["role"] for entry in entries[3:]] == [
        *("system", "user", "assistant")
    ]
    assert "Lost" not in str(entries)


def test_command_explains_an_unwritable_session(
    server: FakeServer, tmp_path: Path
) -> None:
    (tmp_path / "home" / ".ppi").write_text("", encoding="utf-8")
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert "Could not save" in result.stderr
    assert "--no-session" in result.stderr
    assert "Traceback" not in result.stderr


async def test_missing_working_directory_is_explained(tmp_path: Path) -> None:
    (tmp_path / "project").rmdir()
    with pytest.raises(PpiError, match="directory no longer exists"):
        await create_agent_session()


async def test_deleted_file_is_reported_not_recreated(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session() as session:
        await session.prompt("Hi")
        assert session.session_file
        session.session_file.unlink()
        with pytest.raises(SessionFileError, match="No such file"):
            await session.prompt("More")
        assert not session.session_file.exists()


FULL_DISK = """
import asyncio, resource, signal, sys
from ppi import SessionFileError, create_agent_session

async def main():
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    async with await create_agent_session() as session:
        await session.prompt("Hi")
        size = session.session_file.stat().st_size
        _, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        resource.setrlimit(resource.RLIMIT_FSIZE, (size + 50, hard))
        try:
            # Longer than the limit itself, which macOS compares with the entry alone.
            await session.prompt("Lost" * size)
        except SessionFileError as error:
            print(error)
        assert session.session_file.stat().st_size == size
        resource.setrlimit(resource.RLIMIT_FSIZE, (hard, hard))
        await session.prompt("More")

asyncio.run(main())
"""


def test_half_written_entry_is_removed(server: FakeServer, sessions: Path) -> None:
    """A limit on the file size stands in for a disk that fills up within a line."""
    server.reply(*anthropic_reply("Hello"))
    server.reply(*anthropic_reply("Again"))
    result = subprocess.run(
        [PPI.with_name("python"), "-c", FULL_DISK],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert (result.returncode, result.stderr) == (0, "")
    assert "File too large" in result.stdout
    (path,) = sessions.glob("*/*.jsonl")
    entries = read(path)
    assert len(entries) == 8
    assert "Lost" not in str(entries)
    assert entries[6]["parentId"] == entries[5]["id"]


async def test_unsaved_session_writes_nothing(
    server: FakeServer, tmp_path: Path
) -> None:
    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session(persist=False) as session:
        await session.prompt("Hi")
        assert session.session_file is None
        assert session.last_assistant_text == "Hello"
    assert list((tmp_path / "home").iterdir()) == []


@pytest.mark.parametrize(("args", "saved"), [([], [".ppi"]), (["--no-session"], [])])
def test_command_saves_unless_told_not_to(
    server: FakeServer, tmp_path: Path, args: list[str], saved: list[str]
) -> None:
    server.reply(*anthropic_reply("Hello"))
    result = run(*args, "-p", "Hi")
    assert (result.returncode, result.stdout, result.stderr) == (0, "Hello\n", "")
    # Pi's own directory, .pi, would show up here too.
    assert [path.name for path in (tmp_path / "home").iterdir()] == saved
    assert list((tmp_path / "project").iterdir()) == []


async def continue_in_pi(server: FakeServer, tmp_path: Path, original: Path) -> Path:
    """Let pi answer "More" with "Welcome" in a copy of the session, and return that."""
    pi = shutil.which("pi")
    if not pi:
        pytest.skip(f"pi {VERSION} is not installed")
    home = tmp_path / "pi"
    home.mkdir()
    found = run_pi(pi, home, home, server, "--version").strip()
    if found != VERSION:
        pytest.skip(f"needs pi {VERSION}, found {found}")
    copy = home / "copy.jsonl"
    shutil.copyfile(original, copy)
    server.reply(*anthropic_reply("Welcome"))
    project = tmp_path / "project"
    args = ("--session", str(copy), "-p", "More")
    output = await asyncio.to_thread(run_pi, pi, home, project, server, *args)
    assert output == "Welcome\n"
    return copy


async def test_pi_continues_a_copy(server: FakeServer, tmp_path: Path) -> None:
    calls = [("read", {"path": "gone.txt"}), ("bash", {"command": "echo hi"})]
    server.reply(*anthropic_tools(*calls))
    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session() as session:
        await session.prompt("Hi")
    assert session.session_file
    original = session.session_file.read_bytes()
    copy = await continue_in_pi(server, tmp_path, session.session_file)

    body = server.requests[-1].body
    assert body["model"] == "claude-opus-5-6"
    blocks = [
        block
        for message in body["messages"]
        if message["role"] != "system"
        for block in message["content"]
    ]
    assert [(block["name"], block["input"]) for block in blocks[1:3]] == calls
    failed, done = blocks[3:5]
    assert "No such file" in failed["content"]
    assert (failed["tool_use_id"], failed["is_error"]) == ("toolu_0", True)
    assert (done["tool_use_id"], done["content"]) == ("toolu_1", "hi\n")
    assert [block["text"] for block in (blocks[0], *blocks[5:])] == [
        *("Hi", "Hello", "More")
    ]
    # Pi skips lines it cannot read and rewrites files it has to migrate.
    assert copy.read_bytes().startswith(original)
    ours, entries = read(session.session_file), read(copy)
    assert entries[len(ours)]["parentId"] == ours[-1]["id"]
    assert entries[-1]["message"]["content"] == [{"type": "text", "text": "Welcome"}]
    assert session.session_file.read_bytes() == original
