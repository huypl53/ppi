"""Resuming, forking, naming and importing sessions."""

import asyncio
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from fake_server import (
    Barrier,
    FakeServer,
    anthropic_reply,
    anthropic_tools,
    openai_call,
    openai_reply,
    openai_tools,
    responses_call,
    responses_message,
    responses_reasoning,
    responses_reply,
)
from real_pi import FIXTURES, run_pi
from test_abort import SIGNALS, started
from test_cli import PPI, run
from test_extensions import USAGE as SPENT
from test_sessions import Entry, read

from ppi import (
    ExtensionAPI,
    ExtensionError,
    ModelNotFoundError,
    PpiError,
    SessionFileError,
    ToolResult,
    create_agent_session,
    fork_session,
    import_session,
    list_sessions,
    session_info,
)

TOOLS = ["read", "bash", "edit", "write"]
USAGE = {
    **{"input": 1, "output": 2, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 3},
    "cost": {"input": 1, "output": 1, "cacheRead": 0, "cacheWrite": 0, "total": 2},
}

LUNA = "openai/gpt-6-luna"


@pytest.fixture(autouse=True)
def openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-key")


async def talk(*prompts: str, file: Path | None = None, **options: Any) -> Path:
    async with await create_agent_session(session_file=file, **options) as session:
        for prompt in prompts:
            await session.prompt(prompt)
        assert session.session_file
        return session.session_file


def user(content: object, **more: object) -> Entry:
    message = {"role": "user", "content": content, "timestamp": 1}
    return {"type": "message", "message": message | more}


def answer(*content: object, stop: str = "stop", **more: object) -> Entry:
    return {
        "type": "message",
        "message": {
            "role": "assistant",
            "content": list(content),
            "api": "anthropic-messages",
            "provider": "anthropic",
            "model": "claude-opus-5-6",
            "usage": USAGE,
            "stopReason": stop,
            "timestamp": 1,
            **more,
        },
    }


def text(value: str) -> Entry:
    return {"type": "text", "text": value}


def call(id_: str, name: str = "read") -> Entry:
    return {"type": "toolCall", "id": id_, "name": name, "arguments": {"path": "x"}}


def result(id_: str, *content: object) -> Entry:
    message = {"role": "toolResult", "toolCallId": id_, "toolName": "read"}
    more = {"content": list(content), "isError": False, "timestamp": 1}
    return {"type": "message", "message": message | more}


def write(path: Path, *entries: Entry, version: int | None = 3, **more: object) -> Path:
    """A session as pi would write it, with the IDs e1, e2 and so on."""
    header = {"type": "session", "version": version, "id": "abc", "cwd": os.getcwd()}
    if version is None:
        del header["version"]
    lines: list[Entry] = [header | more]
    parent = None
    for number, entry in enumerate(entries, 1):
        time = {"timestamp": "2026-12-24T08:58:44.259Z"}
        if version in (2, 3):
            entry = {"id": f"e{number}", "parentId": parent, **time, **entry}
            parent = entry["id"]
        lines.append(entry)
    data = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
    path.write_text(data, encoding="utf-8")
    return path


async def ask(server: FakeServer, source: Path, **options: Any) -> list[Any]:
    """Import and continue a session, and return the messages the model got."""
    server.reply(*anthropic_reply("Sure"))
    await talk("Go on", file=import_session(source), **options)
    return conversation(server)


def conversation(server: FakeServer, number: int = -1) -> list[Any]:
    """The last request, with each block of text as the text alone."""
    return [
        (
            message["role"],
            *(block.get("text", block) for block in message["content"]),
        )
        for message in server.requests[number].body["messages"]
    ]


# Continuing


async def test_resumed_session_goes_on_where_it_ended(
    server: FakeServer, tmp_path: Path
) -> None:
    (tmp_path / "project" / "x").write_text("Milk", encoding="utf-8")
    server.reply(*anthropic_tools(("read", {"path": "x"})))
    server.reply(*anthropic_reply("One"))
    path = await talk("Hi")
    before = path.read_bytes()

    server.reply(*anthropic_reply("Two"))
    async with await create_agent_session(session_file=path) as session:
        assert session.session_file == path.resolve()
        assert [message["role"] for message in session.messages] == [
            *("system", "user", "assistant", "toolResult", "assistant")
        ]
        assert path.read_bytes() == before
        earlier = session.usage
        await session.prompt("More")
        assert session.usage["output"] == earlier["output"] * 3 // 2 == 45

    first, last = server.requests[1].body, server.requests[2].body
    assert last["system"] == first["system"]
    assert last["tools"] == first["tools"]
    assert last["messages"][: len(first["messages"])] == first["messages"]
    assert conversation(server)[3:] == [("assistant", "One"), ("user", "More")]
    assert path.read_bytes().startswith(before)
    entries = read(path)
    old = len(entries) - 2
    assert json.loads(before.splitlines()[-1])["id"] == entries[old - 1]["id"]
    # Nothing has changed, so nothing but the messages is recorded.
    assert [entry["message"]["role"] for entry in entries[old:]] == [
        *("user", "assistant")
    ]
    assert entries[old]["parentId"] == entries[old - 1]["id"]


async def test_latest_session_of_the_directory_comes_first(
    server: FakeServer, tmp_path: Path
) -> None:
    paths = []
    # Pi's name for the folder is the same for the last two.
    for name in ("a", "b/c", "b-c"):
        (tmp_path / name).mkdir(parents=True)
        os.chdir(tmp_path / name)
        assert list(list_sessions()) == []
        server.reply(*anthropic_reply("Hello"))
        paths.append(await talk(f"In {name}"))
    server.reply(*anthropic_reply("Hello"))
    newer = await talk("Newer")
    assert [info.path for info in list_sessions()] == [newer, paths[2]]
    server.reply(*anthropic_reply("Hello"))
    await talk("Again", file=paths[2])
    first, second = list_sessions()
    assert (first.path, second.path) == (paths[2], newer)
    assert list(first.user_messages.values()) == ["In b-c", "Again"]
    assert first.id in first.path.name
    assert first.modified >= second.modified


def test_command_continues_the_latest_or_another_session(
    server: FakeServer, tmp_path: Path
) -> None:
    for reply in ("A", "B", "C", "D", "E", "F"):
        server.reply(*anthropic_reply(reply))
    # Without a session, it starts one, as in pi.
    assert run("--continue", "-p", "one").stdout == "A\n"
    assert run("-p", "two", "--name", "Sec\nond\x1b[2J").stdout == "B\n"
    assert run("-c", "-p", "three").stdout == "C\n"
    assert conversation(server)[::2] == [("user", "two"), ("user", "three")]

    listed = run("--resume", "-p", "four", typed="1\n")
    assert (listed.returncode, listed.stdout) == (0, "D\n")
    first, second, _ = listed.stderr.split("\n")
    assert first.startswith("   1  2")
    assert first.endswith("  one")
    assert second.endswith("  Sec ond?[2J")
    assert conversation(server)[::2] == [("user", "one"), ("user", "four")]

    older = list(list_sessions())[1]
    assert run("--session", older.id[:13], "-p", "five").stdout == "E\n"
    os.chdir(tmp_path)
    assert run("--session", str(older.path), "-p", "six").stdout == "F\n"
    assert len(conversation(server)) == 7
    assert str(older.cwd) in server.requests[-1].body["system"]


@pytest.mark.parametrize("typed", ["", "0\n", "2\n", "x\n"])
def test_command_does_nothing_without_a_choice(server: FakeServer, typed: str) -> None:
    server.reply(*anthropic_reply("A"))
    assert run("-p", "one").returncode == 0
    listed = run("--resume", "-p", "two", typed=typed)
    assert (listed.returncode, listed.stdout) == (1, "")
    assert "No session was chosen" in listed.stderr
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    ("args", "reason"),
    [
        (["--resume"], "no session yet"),
        (["--session", "abc"], "no session with the ID abc"),
        (["--session", "gone.jsonl"], "No such file"),
        (["--import", "gone.jsonl"], "No such file"),
        (["--fork", "./"], "directory"),
    ],
)
def test_command_explains_a_missing_session(args: list[str], reason: str) -> None:
    failed = run(*args, "-p", "Hi")
    assert (failed.returncode, failed.stdout) == (1, "")
    assert reason in failed.stderr
    assert "Traceback" not in failed.stderr


@pytest.mark.parametrize("how", ["closed", "bytes", "huge"])
def test_command_survives_an_answer_that_is_none(server: FakeServer, how: str) -> None:
    server.reply(*anthropic_reply("A"))
    assert run("-p", "one").returncode == 0
    (info,) = list_sessions()
    typed = {"closed": b"", "bytes": b"\xff\n", "huge": b"1" * 5000 + b"\n"}[how]
    close = "<&-" if how == "closed" else ""
    for args in (["-r"], ["--fork", info.id]):
        done = subprocess.run(
            ["sh", "-c", f'exec "$@" {close}', "sh", PPI, *args, "-p", "two"],
            # Whatever the machine uses, so that the bytes cannot be decoded.
            env={**os.environ, "LC_ALL": "en_US.UTF-8", "PYTHONUTF8": "0"},
            input=typed,
            check=False,
            capture_output=True,
            timeout=30,
        )
        assert done.returncode == 1
        assert b"was chosen. Enter a number" in done.stderr
        assert b"Traceback" not in done.stderr
    assert len(server.requests) == 1


@pytest.mark.parametrize("option", ["--session", "--fork", "--import"])
def test_command_refuses_an_empty_name(server: FakeServer, option: str) -> None:
    server.reply(*anthropic_reply("A"))
    assert run("-p", "one").returncode == 0
    refused = run(option, "", "-p", "two", typed="1\n")
    assert refused.returncode == 2
    assert f"{option}: must not be empty" in refused.stderr
    assert len(server.requests) == 1


def test_text_of_an_import_cannot_control_the_terminal(
    server: FakeServer, tmp_path: Path
) -> None:
    evil = "m\x1b]0;title\x07\x9b2J"
    known = {"provider": "openai", "model": evil}
    entry = answer(text("Hello"), **known)
    source = write(tmp_path / "a\x1b[2Jb.jsonl", user("Hi"), entry)
    address = {"openai": {"baseUrl": f"{server.url}/v1"}}
    settings = tmp_path / "home" / ".ppi" / "settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"providers": address}), encoding="utf-8")
    server.reply(*responses_reply(responses_message("msg_1", "Sure")))
    warned = run("--import", str(source), "-p", "Go on")
    assert (warned.returncode, warned.stdout) == (0, "Sure\n")
    assert "prices of openai/m?]0;title??2J are" in warned.stderr
    import_session(source)
    several = run("--session", "abc", "-p", "Hi")
    assert "a?[2Jb-1.jsonl\n" in several.stderr
    entry["message"]["provider"] = evil
    other = write(tmp_path / "c.jsonl", user("Hi"), entry)
    unknown = run("--import", str(other), "-p", "Hi")
    broken = write(tmp_path / "d.jsonl", user("Hi"), id="x", cwd="/gone\x1b[2J")
    broken.write_text('{"type":"session","id":"\x1b"}', encoding="utf-8")
    missing = run("--import", str(broken), "-p", "Hi")
    for done in (warned, several, unknown, missing):
        assert not {"\x1b", "\x07", "\x9b"} & set(done.stderr)
        assert "Traceback" not in done.stderr


async def test_path_with_a_nul_byte_is_explained() -> None:
    for use in (session_info, fork_session, import_session):
        with pytest.raises(SessionFileError, match="Could not open"):
            use("a\0b.jsonl")
    with pytest.raises(SessionFileError, match="Could not open"):
        await create_agent_session(session_file="a\0b.jsonl")


async def test_listing_skips_what_is_not_a_file(server: FakeServer) -> None:
    server.reply(*anthropic_reply("One"))
    path = await talk("a")
    os.mkfifo(path.with_name("pipe.jsonl"))
    # Such as import leaves behind if it is killed.
    path.with_name("empty.jsonl").touch()
    server.reply(*anthropic_reply("Two"))
    assert run("-c", "-p", "b").stdout == "Two\n"
    assert [info.path for info in list_sessions()] == [path]


async def test_unreadable_latest_session_is_not_passed_over(server: FakeServer) -> None:
    server.reply(*anthropic_reply("One"))
    path = await talk("a")
    before = path.read_bytes()
    latest = path.with_name("latest.jsonl")
    latest.write_text('{"type":"sess', encoding="utf-8")
    failed = run("-c", "-p", "b")
    assert (failed.returncode, failed.stdout) == (1, "")
    assert f"{latest} is not a session" in failed.stderr
    assert "--resume" in failed.stderr
    assert path.read_bytes() == before
    server.reply(*anthropic_reply("Two"))
    assert run("--resume", "-p", "b", typed="1\n").stdout == "Two\n"


async def test_name_is_stored_as_in_pi(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session() as session:
        session.set_name("  First\ntry ")
        assert session.name == "First try"
        await session.prompt("Hi")
        path = session.session_file
    assert path
    entries = read(path)
    named = next(entry for entry in entries if entry["type"] == "session_info")
    assert named["name"] == "First try"
    async with await create_agent_session(session_file=path) as session:
        assert session.name == "First try"
        session.set_name("Second")
        assert session_info(path).name == "Second"
        session.set_name("")
        assert session.name is None
    assert session_info(path).name is None
    assert read(path)[: len(entries)] == entries


async def test_another_model_goes_on_and_is_recorded(server: FakeServer) -> None:
    settings = {"providers": {"local": {"baseUrl": f"{server.url}/v1"}}}
    server.reply(*anthropic_reply("One"))
    path = await talk("Hi")
    server.reply(*openai_reply("Two"))
    await talk("More", file=path, model="local/m", settings=settings)
    switch, level, *_ = read(path)[6:]
    assert switch["modelId"] == "m"
    # Nothing is known about how it thinks, so it is not asked to.
    assert level["thinkingLevel"] == "off"
    # From here on it is the model of the session, which the settings must know.
    with pytest.raises(ModelNotFoundError, match="own model.*local/m.*--model"):
        await talk("Again", file=path)
    server.reply(*openai_reply("Three"))
    await talk("Again", file=path, settings=settings)
    roles = [message["role"] for message in server.requests[-1].body["messages"]]
    assert roles == ["system", *("user", "assistant") * 2, "user"]


# Forking


async def test_fork_leaves_out_the_message_and_what_follows(server: FakeServer) -> None:
    for reply in ("One", "Two", "Three"):
        server.reply(*anthropic_reply(reply))
    source = await talk("a", "b", "c")
    before, changed = source.read_bytes(), source.stat().st_mtime_ns
    messages = session_info(source).user_messages
    assert list(messages.values()) == ["a", "b", "c"]
    fork = fork_session(source, list(messages)[1])

    header, *entries = read(fork)
    parent, *originals = read(source)
    assert header["parentSession"] == str(source)
    assert header["id"] != parent["id"]
    assert header["id"] in fork.name
    assert header | parent == {"parentSession": str(source), **parent}
    assert entries == originals[:5]
    assert fork.stat().st_mode & 0o777 == 0o600

    server.reply(*anthropic_reply("Other"))
    await talk("d", file=fork)
    assert conversation(server) == [("user", "a"), ("assistant", "One"), ("user", "d")]
    assert (source.read_bytes(), source.stat().st_mtime_ns) == (before, changed)
    assert [info.path for info in list_sessions()] == [fork, source]


async def test_fork_from_the_first_message_starts_anew(server: FakeServer) -> None:
    server.reply(*anthropic_reply("One"))
    source = await talk("a")
    fork = fork_session(source, next(iter(session_info(source).user_messages)))
    server.reply(*anthropic_reply("Two"))
    await talk("b", file=fork)
    assert conversation(server) == [("user", "b")]
    assert len(read(fork)) == len(read(source))


async def test_only_the_users_messages_can_be_forked(server: FakeServer) -> None:
    server.reply(*anthropic_reply("One"))
    source = await talk("a")
    for entry_id in (read(source)[-1]["id"], "nope"):
        with pytest.raises(SessionFileError, match="no user message with the ID"):
            fork_session(source, entry_id)
    assert [info.path for info in list_sessions()] == [source]


@pytest.mark.parametrize("cut", [b"", b"\n", b'\n{"type":"mess'])
async def test_whole_session_can_be_forked(
    server: FakeServer, tmp_path: Path, cut: bytes
) -> None:
    """Also with other branches, and with what ppi cannot read."""
    source = write(
        tmp_path / "pi.jsonl",
        user("Hi"),
        answer(text("Hello")),
        user("Other branch"),
        {"parentId": "e2", **user("More")},
        answer(text("Sure")),
        cwd="/gone/away",
    )
    source.write_bytes(source.read_bytes().removesuffix(b"\n") + cut)
    before = source.read_bytes()
    fork = fork_session(source)
    header, *lines = fork.read_bytes().split(b"\n")
    assert lines == before.split(b"\n")[1:]
    assert json.loads(header)["parentSession"] == str(source)
    assert json.loads(header)["cwd"] == os.getcwd()
    server.reply(*anthropic_reply("Yes"))
    await talk("Go on", file=fork)
    assert [turn[1] for turn in conversation(server)] == [
        *("Hi", "Hello", "More", "Sure", "Go on")
    ]
    assert source.read_bytes() == before


def test_command_forks_the_whole_session(server: FakeServer) -> None:
    server.reply(*anthropic_reply("One"))
    run("-p", "a")
    (source,) = list_sessions()
    server.reply(*anthropic_reply("Two"))
    forked = run("--fork", source.id, "-p", "b", typed="2\n")
    assert (forked.returncode, forked.stdout) == (0, "Two\n")
    assert "   2  (the whole session)\n" in forked.stderr
    assert conversation(server) == [("user", "a"), ("assistant", "One"), ("user", "b")]


@pytest.mark.parametrize(
    "why",
    [
        "unknown model",
        "no key",
        "settings",
        "own model",
        "no key, but a name",
        "extension",
    ],
)
@pytest.mark.parametrize("option", ["--fork", "--import"])
def test_failed_command_leaves_no_copy(
    server: FakeServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    option: str,
    why: str,
) -> None:
    server.reply(*anthropic_reply("One"))
    assert run("-p", "a").returncode == 0
    (latest,) = list_sessions()
    folder = latest.path.parent
    author = {"provider": "gone"} if why == "own model" else {}
    entries = [user("Hi"), answer(text("Hello"), **author), user("More")]
    source = write(tmp_path / "pi.jsonl", *entries)
    args = ["--model", "nope"] if why == "unknown model" else []
    if why.startswith("no key"):
        monkeypatch.delenv("ANTHROPIC_API_KEY")
    if "name" in why:
        args = ["--name", "x"]
    if why == "extension":
        Path("broken.py").write_text("def extension(pi):\n    1 / 0\n", "utf-8")
        args = ["-e", "broken.py"]
    if why == "settings":
        (tmp_path / "home" / ".ppi" / "settings.json").write_text("{", "utf-8")
    before = {path: path.read_bytes() for path in folder.iterdir()}
    for _ in range(2):
        failed = run(option, str(source), *args, "-p", "x", typed="2\n")
        assert (failed.returncode, failed.stdout) == (1, "")
        assert "Traceback" not in failed.stderr
        assert {path: path.read_bytes() for path in folder.iterdir()} == before
    assert source.exists()


def test_copy_stays_once_the_prompt_is_part_of_it(
    server: FakeServer, tmp_path: Path
) -> None:
    source = write(tmp_path / "pi.jsonl", user("Hi"), answer(text("Hello")))
    # Unlike a broken connection, this is not tried again.
    error = {"type": "error", "error": {"type": "authentication_error"}}
    server.reply(json.dumps(error), status=401)
    failed = run("--import", str(source), "-p", "Go on")
    assert failed.returncode == 1
    (info,) = list_sessions()
    assert list(info.user_messages.values()) == ["Hi", "Go on"]


def test_command_forks_from_a_chosen_message(server: FakeServer) -> None:
    for reply in ("One", "Two", "Three"):
        server.reply(*anthropic_reply(reply))
    run("-p", "a")
    run("-c", "-p", "b")
    (source,) = list_sessions()
    before = source.path.read_bytes()
    forked = run("--fork", source.id, "-p", "c", typed="2\n")
    assert (forked.returncode, forked.stdout) == (0, "Three\n")
    assert forked.stderr == (
        "   1  a\n   2  b\n   3  (the whole session)\nNumber of the message: "
    )
    assert conversation(server) == [("user", "a"), ("assistant", "One"), ("user", "c")]
    assert source.path.read_bytes() == before


def test_message_of_an_extension_is_listed_as_its_own(server: FakeServer) -> None:
    Path("asks.py").write_text(
        "def extension(pi):\n"
        "    @pi.register_command('ask')\n"
        "    def ask(args, ctx):\n"
        "        pi.send_user_message('Mine')\n",
        encoding="utf-8",
    )
    for reply in ("One", "Two", "Three", "Four"):
        server.reply(*anthropic_reply(reply))
    run("-e", "asks.py", "-p", "/ask")
    run("-c", "-p", "Yours")
    (source,) = list_sessions()
    resumed = run("-r", "-p", "c", typed="1\n")
    assert "  [asks.py] Mine\n" in resumed.stderr
    forked = run("--fork", source.id, "-p", "c", typed="2\n")
    assert "   1  [asks.py] Mine\n   2  Yours\n" in forked.stderr


# Importing


@pytest.mark.parametrize("version", [None, 1, 2, 3])
async def test_import_converts_the_copy_only(
    server: FakeServer, tmp_path: Path, version: int | None
) -> None:
    old = version in (None, 1)
    custom = {"role": "custom" if version == 3 else "hookMessage", "content": "Note"}
    entries: list[Entry] = [
        user("Forgotten"),
        answer(text("Gone")),
        user("Kept", future=[1.5, "é\u2028"]),
        {
            "type": "compaction",
            "summary": "Before",
            "tokensBefore": 9,
            # The header counts too.
            **({"firstKeptEntryIndex": 3} if old else {"firstKeptEntryId": "e3"}),
        },
        {"type": "message", "message": custom},
        {"type": "from_the_future", "data": {"a": None}},
        answer(text("Yes")),
    ]
    source = write(tmp_path / "old.jsonl", *entries, version=version, extra={"x": 1})
    with source.open("ab") as file:
        file.write(b'{"type": "message", "mess\n')
    before = source.read_bytes()
    messages = await ask(server, source)
    assert source.read_bytes() == before
    assert [name for name in os.listdir(tmp_path) if "jsonl" in name] == [source.name]
    summary = (
        "The conversation history before this point was compacted into the following "
        "summary:\n\n<summary>\nBefore\n</summary>"
    )
    assert messages == [
        ("user", summary),
        ("user", "Kept"),
        ("user", "Note"),
        ("assistant", "Yes"),
        ("user", "Go on"),
    ]
    (info,) = list_sessions()
    assert (info.path.name, info.id) == ("old.jsonl", "abc")
    lines = info.path.read_bytes().split(b"\n")
    assert lines[8] == b'{"type": "message", "mess'
    header, *copied = [json.loads(line) for line in lines[:8]]
    assert (header["version"], header["extra"]) == (3, {"x": 1})
    ids = [entry["id"] for entry in copied]
    assert [entry["parentId"] for entry in copied] == [None, *ids[:-1]]
    assert copied[3]["firstKeptEntryId"] == ids[2]
    assert "firstKeptEntryIndex" not in copied[3]
    for original, entry in zip(entries, copied, strict=True):
        if original["type"] in ("message", "from_the_future"):
            if original.get("message") == custom:
                original = {"type": "message", "message": {**custom, "role": "custom"}}
            assert original.items() <= entry.items()


@pytest.mark.parametrize("version", [1, 2])
async def test_number_that_json_cannot_hold_becomes_null(
    server: FakeServer, tmp_path: Path, version: int
) -> None:
    source = write(tmp_path / "old.jsonl", user("Hi", big=7), version=version)
    if version == 2:
        source = write(
            source, {"id": "e1", "parentId": None, **user("Hi", big=7)}, version=2
        )
    data = source.read_text("utf-8").replace("7}", "[1e999, -1e999, 1.5]}")
    source.write_text(data, encoding="utf-8")
    copy = import_session(source)
    assert '"big":[null,null,1.5]' in copy.read_text(encoding="utf-8")


@pytest.mark.parametrize("change", ["{}/", "{}/../{name}", "/{}", "{}/./"])
async def test_directory_of_an_import_is_normalized(
    server: FakeServer, tmp_path: Path, change: str
) -> None:
    cwd = change.format(os.getcwd(), name=Path.cwd().name)
    source = write(tmp_path / "pi.jsonl", user("Hi"), cwd=cwd)
    await ask(server, source)
    (info,) = list_sessions()
    assert info.cwd == os.getcwd()
    assert f"<cwd>\n{os.getcwd()}\n</cwd>" in server.requests[-1].body["system"]


async def test_directory_of_an_import_may_be_a_link(
    server: FakeServer, tmp_path: Path
) -> None:
    link = tmp_path / "link"
    link.symlink_to(os.getcwd())
    source = write(tmp_path / "pi.jsonl", user("Hi"), cwd=f"{link}/")
    assert session_info(import_session(source)).cwd == str(link)


async def test_second_import_does_not_replace_the_first(tmp_path: Path) -> None:
    source = write(tmp_path / "old.jsonl", user("Hi"))
    first, second = import_session(source), import_session(source)
    assert (first.name, second.name) == ("old.jsonl", "old-1.jsonl")
    assert first.read_bytes() == second.read_bytes()
    assert first.stat().st_mode & 0o777 == 0o600
    failed = run("--session", "abc", "-p", "Hi")
    assert f"Several sessions have the ID abc. Give a path:\n{second}" in failed.stderr


def test_command_imports_and_continues(server: FakeServer, tmp_path: Path) -> None:
    source = write(tmp_path / "old.jsonl", user("Hi"), answer(text("Hello")))
    server.reply(*anthropic_reply("Sure"))
    done = run("--import", str(source), "-p", "Go on")
    assert (done.returncode, done.stdout, done.stderr) == (0, "Sure\n", "")
    assert conversation(server) == [
        *(("user", "Hi"), ("assistant", "Hello"), ("user", "Go on"))
    ]


async def test_unknown_entries_and_fields_survive_everything(
    server: FakeServer, tmp_path: Path
) -> None:
    source = write(
        tmp_path / "new.jsonl",
        {"type": "hologram", "depth": 3},
        user("Hi", mood="good"),
        answer(text("Hello"), {"type": "smell", "data": "x"}, tint=7),
        {"type": "hologram", "depth": 4, "nested": {"n": 1.0}},
        user("More"),
        future="yes",
    )
    lines = source.read_bytes().split(b"\n")[:-1]
    copy = import_session(source)
    assert copy.read_bytes() == source.read_bytes()
    assert await ask(server, source) == [
        *(("user", "Hi"), ("assistant", "Hello"), ("user", "More"), ("user", "Go on"))
    ]
    (resumed, _) = list_sessions()
    assert resumed.path.read_bytes().split(b"\n")[: len(lines)] == lines
    fork = fork_session(resumed.path, "e5")
    assert fork.read_bytes().split(b"\n")[1:-1] == lines[1:5]


async def test_nothing_is_written_outside_ppis_directory(tmp_path: Path) -> None:
    source = write(tmp_path / "pi.jsonl", user("Hi"))
    before = source.read_bytes()
    with pytest.raises(SessionFileError, match="Import it"):
        await create_agent_session(session_file=source)
    link = import_session(source).with_name("link.jsonl")
    link.symlink_to(source)
    with pytest.raises(SessionFileError, match="Import it"):
        await create_agent_session(session_file=link)
    assert source.read_bytes() == before


@pytest.mark.parametrize("cwd", ["/gone/away", "", ".", 5, None, "a\0b"])
async def test_session_of_a_missing_directory_can_be_forked(
    server: FakeServer, tmp_path: Path, cwd: object
) -> None:
    source = write(tmp_path / "pi.jsonl", user("Hi"), user("More"), cwd=cwd)
    with pytest.raises(SessionFileError, match="does not exist.*fork"):
        import_session(source)
    assert not (tmp_path / "home" / ".ppi").exists()
    server.reply(*anthropic_reply("Sure"))
    await talk("Go on", file=fork_session(source, "e2"), model="claude-opus-5-6")
    assert conversation(server) == [("user", "Hi"), ("user", "Go on")]


# The context


async def test_context_follows_pis_rules(server: FakeServer, tmp_path: Path) -> None:
    system = {"role": "system", "content": "", "sections": {"old": "Old"}}
    shell = {"role": "bashExecution", "command": "ls", "output": "x", "exitCode": 2}
    silent = {"role": "bashExecution", "command": "true", "output": "", "exitCode": 0}
    source = write(
        tmp_path / "pi.jsonl",
        {"type": "message", "message": {**system, "timestamp": 1}},
        user("Summarized"),
        answer(text("Summarized too")),
        {"type": "compaction", "summary": "Older", "firstKeptEntryId": "e2"},
        user("Kept"),
        {"type": "message", "message": {**system, "timestamp": 2}},
        answer(text("Failed"), stop="error"),
        {"type": "context_edit", "targetId": "e7", "replacement": None},
        answer(text("Long story")),
        {
            "type": "compaction",
            "summary": "Newer",
            "firstKeptEntryId": "e5",
            "systemMessage": {
                **system,
                "content": "Be kind.",
                "toolsAdded": [{"name": "grep", "description": "", "parameters": {}}],
            },
        },
        {
            "type": "context_edit",
            "targetId": "e9",
            "replacement": {"content": "Lost edit"},
        },
        {"type": "context_edit", "targetId": "e9", "replacement": {"content": "Short"}},
        {"type": "custom_message", "customType": "x", "content": "Custom"},
        {"type": "custom", "customType": "x", "data": "Not for the model"},
        {"type": "branch_summary", "fromId": "e1", "summary": "Tried"},
        {"type": "message", "message": shell},
        {"type": "message", "message": {**silent, "cancelled": True}},
        {"type": "message", "message": {**shell, "excludeFromContext": True}},
        {"type": "label", "targetId": "e5", "label": "mark"},
    )
    assert await ask(server, source) == [
        (
            "user",
            "The conversation history before this point was compacted into the "
            "following summary:\n\n<summary>\nNewer\n</summary>",
        ),
        ("user", "Kept"),
        ("assistant", "Short"),
        ("user", "Custom"),
        (
            "user",
            "The following is a summary of a branch that this conversation came back "
            "from:\n\n<summary>\nTried</summary>",
        ),
        ("user", "Ran `ls`\n```\nx\n```\n\nCommand exited with code 2"),
        ("user", "Ran `true`\n(no output)\n\n(command cancelled)"),
        ("user", "Go on"),
    ]
    body = server.requests[-1].body
    assert body["system"].startswith("Be kind.\n\nYou are a coding assistant")
    assert "Old" not in body["system"]
    assert [tool["name"] for tool in body["tools"]] == TOOLS
    # What was sent is also what the file says, as a change of what it said before.
    (info,) = list_sessions()
    change = read(info.path)[-3]["message"]
    assert change["sections"]["old"] is None
    assert change["toolsRemoved"] == [{"name": "grep"}]
    assert [tool["name"] for tool in change["toolsAdded"]] == TOOLS


async def test_kept_answers_do_not_shrink_the_next_one(
    server: FakeServer, tmp_path: Path
) -> None:
    """Their token counts are from before the compaction."""
    full = answer(text("Long"), usage={**USAGE, "totalTokens": 990_000})
    source = write(
        tmp_path / "pi.jsonl",
        user("Hi"),
        full,
        {"type": "compaction", "summary": "Short", "firstKeptEntryId": "e2"},
    )
    await ask(server, source)
    assert server.requests[-1].body["max_tokens"] == 128_000


async def test_changes_of_the_prompt_add_up(server: FakeServer, tmp_path: Path) -> None:
    def system(**more: object) -> Entry:
        message = {"role": "system", "content": "", "timestamp": 1}
        return {"type": "message", "message": message | more}

    tool = {"name": "grep", "description": "Search", "parameters": {}}
    source = write(
        tmp_path / "pi.jsonl",
        system(sections={"one": "1", "two": "2"}, toolsAdded=[tool]),
        user("Hi"),
        system(sections={"one": None, "three": "3"}, toolsRemoved=[{"name": "grep"}]),
        system(content=[text("Extra")]),
    )
    async with await create_agent_session(
        session_file=import_session(source)
    ) as session:
        message = session.messages[0]
        assert message["role"] == "system"
        assert message["content"] == "Extra"
        assert message["sections"] == {"two": "2", "three": "3"}
        assert message.get("toolsAdded") == []


@pytest.mark.parametrize("blank", ["", " \n", None])
async def test_user_speaks_first_also_after_a_blank_message(
    server: FakeServer, tmp_path: Path, blank: str | None
) -> None:
    source = write(tmp_path / "pi.jsonl", user(blank), answer(text("Hello")))
    messages = await ask(server, source)
    assert messages == [
        ("user", "(The start of this conversation is not available.)"),
        *(("assistant", "Hello"), ("user", "Go on")),
    ]


async def test_images_become_a_note(server: FakeServer, tmp_path: Path) -> None:
    image = {"type": "image", "data": "AAAA", "mimeType": "image/png"}
    source = write(
        tmp_path / "pi.jsonl",
        user([text("Look"), image, image, text("Nice")]),
        answer(call("t1"), stop="toolUse"),
        result("t1", image),
    )
    messages = await ask(server, source, model="anthropic/blind")
    note = "image omitted: model does not support images)"
    assert messages[0] == ("user", "Look", f"({note}", "Nice")
    assert messages[2][1]["content"] == f"(tool {note}"
    assert "AAAA" not in str(server.requests[-1].body)
    (info,) = list_sessions()
    assert "AAAA" in info.path.read_text(encoding="utf-8")


@pytest.mark.parametrize("model", ["anthropic/claude-opus-5-6", "local/m", LUNA])
async def test_broken_conversation_is_valid_for_every_provider(
    server: FakeServer, tmp_path: Path, model: str
) -> None:
    long_id = "call_1|" + "x" * 80
    source = write(
        tmp_path / "pi.jsonl",
        answer(text("I speak first")),
        result("t0", text("Nobody asked")),
        user("Hi"),
        answer(call("t1"), call("t2"), call(""), stop="toolUse"),
        {"type": "custom_message", "customType": "x", "content": "Meanwhile"},
        result("t2", text("Two")),
        result("", text("Empty")),
        result("t2", text("Twice")),
        answer(call("t9"), stop="aborted"),
        result("t9", text("Of an aborted answer")),
        answer(call("t8"), stop="error"),
        user(None),
        # The same ID again, as some servers send it.
        answer(call("t1"), call(long_id, "edit file"), model="other", stop="toolUse"),
        result("t1", text("One")),
        result(long_id, text("Long")),
        answer(
            {"type": "thinking", "thinking": "Hm", "thinkingSignature": 5},
            text("Done"),
            {"type": "toolCall", "id": 7, "arguments": "x"},
        ),
    )
    is_anthropic = model.startswith("anthropic")
    if model == LUNA:
        server.reply(*responses_reply(responses_message("msg_1", "Sure")))
    else:
        server.reply(*(anthropic_reply if is_anthropic else openai_reply)("Sure"))
    path = import_session(source)
    options = openai_options(server)
    await talk("Go on", file=path, **options | {"model": model})
    assert read(path)[-1]["message"]["stopReason"] == "stop"
    body = server.requests[-1].body
    # In the shape of chat completions, to check both in the same way.
    messages = body["messages"] if "messages" in body else as_chat(body["input"])

    waiting: list[str] = []
    seen: list[str] = []
    results: list[object] = []
    for message in messages:
        blocks = message["content"] if is_anthropic else [message]
        done = [
            (block.get("tool_use_id") or block.get("tool_call_id"), block["content"])
            for block in blocks
            if block.get("type") == "tool_result" or block.get("role") == "tool"
        ]
        if not done:
            assert waiting == []
        for id_, content in done:
            waiting.remove(id_)
            results.append(content)
        calls = message.get("tool_calls") or []
        if is_anthropic:
            calls = [block for block in blocks if block["type"] == "tool_use"]
        waiting += [item["id"] for item in calls]
        seen += [item["id"] for item in calls]
    assert waiting == []
    assert len(set(seen)) == len(seen) == 6
    assert all(id_ and len(id_) <= 64 and "|" not in id_ for id_ in seen)
    missing = "No result provided"
    assert results == ["Two", "Empty", missing, "One", "Long", missing]
    first = next(message for message in messages if message["role"] != "system")
    assert first["role"] == "user"
    assert "aborted" not in str(messages)


def openai_options(server: FakeServer) -> dict[str, Any]:
    address = {"baseUrl": f"{server.url}/v1"}
    settings = {"providers": {"local": address, "openai": address}}
    return {"model": LUNA, "settings": settings}


def as_chat(items: list[Any]) -> list[Any]:
    messages: list[Any] = []
    for item in items:
        if item.get("type") == "function_call":
            messages.append(
                {"role": "assistant", "tool_calls": [{"id": item["call_id"]}]}
            )
        elif item.get("type") == "function_call_output":
            result = {"tool_call_id": item["call_id"], "content": item["output"]}
            messages.append({"role": "tool", **result})
        else:
            messages.append(item)
    # Calls in a row are of one answer.
    for index in range(len(messages) - 1, 0, -1):
        if "tool_calls" in messages[index] and "tool_calls" in messages[index - 1]:
            messages[index - 1]["tool_calls"] += messages.pop(index)["tool_calls"]
    return messages


async def luna_talk(server: FakeServer) -> Path:
    """Two turns with encrypted reasoning: one with a call, and one with a text."""
    server.reply(
        *responses_reply(
            responses_reasoning("rs_1", "Hm"),
            responses_message("msg_1", "Let me look", phase="commentary"),
            responses_call("fc_1", "call_a", "bash", '{"command": "echo hi"}'),
        )
    )
    final = responses_message("msg_2", "Done", phase="final_answer")
    server.reply(*responses_reply(responses_reasoning("rs_2"), final))
    return await talk("Hi", **openai_options(server))


async def test_encrypted_reasoning_survives_saving_and_resuming(
    server: FakeServer,
) -> None:
    path = await luna_talk(server)
    sent = server.requests[-1].body["input"]
    async with await create_agent_session(
        session_file=path, **openai_options(server)
    ) as session:
        saved = [e["message"] for e in read(path) if e["type"] == "message"]
        assert session.messages[1:] == saved[1:]
    for copy in (import_session(path), path):
        server.reply(*responses_reply(responses_message("msg_3", "Bye")))
        await talk("More", file=copy, **openai_options(server))
        # The fake server refuses reasoning that is not exactly what it gave.
        assert read(copy)[-1]["message"]["stopReason"] == "stop"
        items = server.requests[-1].body["input"]
        assert items[: len(sent)] == sent
        assert items[len(sent) :] == [
            responses_reasoning("rs_2"),
            responses_message("msg_2", "Done", phase="final_answer"),
            {"role": "user", "content": [{"type": "input_text", "text": "More"}]},
        ]


NO_SIGNATURE = [
    *("", "{", "null", "{}", "msg_1", "[" * 100_000),
    *('{"type": "reasoning"}', '{"type": "message", "id": "rs_1", "summary": []}'),
    '{"type": "reasoning", "id": 5, "summary": [], "encrypted_content": "x"}',
    '{"type": "reasoning", "id": "rs_1", "summary": 5, "encrypted_content": "x"}',
    '{"type": "reasoning", "id": "rs_1", "summary": [5], "encrypted_content": "x"}',
    '{"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": null}',
    '{"v": 1, "id": 5, "phase": 5}',
    '{"v": 1, "id": "msg_/", "phase": "other"}',
    *(None, 5),
]


@pytest.mark.parametrize("field", ["thinkingSignature", "textSignature"])
@pytest.mark.parametrize(
    "value", [pytest.param(v, id=str(v)[:80] or "empty") for v in NO_SIGNATURE]
)
async def test_malformed_signature_is_like_a_missing_one(
    server: FakeServer, tmp_path: Path, field: str, value: object
) -> None:
    entries = read(await luna_talk(server))
    for entry in entries:
        for block in entry.get("message", {}).get("content", []):
            if field in block:
                block[field] = value
    source = tmp_path / "source.jsonl"
    lines = [json.dumps(entry) + "\n" for entry in entries]
    source.write_text("".join(lines), encoding="utf-8")
    server.reply(*responses_reply(responses_message("msg_3", "Bye")))
    path = import_session(source)
    await talk("More", file=path, **openai_options(server))
    assert read(path)[-1]["message"].get("errorMessage") is None
    items = server.requests[-1].body["input"]
    said = [item["content"] for item in items if item.get("role") == "assistant"]
    calls = [item for item in items if item.get("type") == "function_call"]
    assert [call["call_id"] for call in calls] == ["call_a"]
    reasoning = [item for item in items if item.get("type") == "reasoning"]
    if field == "textSignature":
        assert said == ["Let me look", "Done"]
        assert len(reasoning) == 2
        assert not any("phase" in item for item in items)
    else:
        assert len(said) == 2
        # What followed the reasoning may only come back with it, or as something new.
        assert not reasoning
        assert not any("id" in item for item in items)


async def test_item_ids_of_an_import_are_sent_once(
    server: FakeServer, tmp_path: Path
) -> None:
    """Some servers give every reply the same ones, and OpenAI refuses that."""
    entries = read(await luna_talk(server))
    messages = [
        {"type": "message", "message": entry["message"]}
        for entry in entries
        if entry["type"] == "message" and entry["message"]["role"] != "system"
    ]
    path = import_session(write(tmp_path / "source.jsonl", *messages, *messages))
    server.reply(*responses_reply(responses_message("msg_3", "Bye")))
    await talk("More", file=path, **openai_options(server))
    assert read(path)[-1]["message"].get("errorMessage") is None
    items = server.requests[-1].body["input"]
    ids = [item["id"] for item in items if "id" in item]
    assert ids == ["rs_1", "msg_1", "fc_1", "rs_2", "msg_2"]
    assert sum(item.get("type") == "function_call" for item in items) == 2


@pytest.mark.parametrize("model", ["anthropic/claude-opus-5-6", "local/m", LUNA])
@pytest.mark.parametrize("same_message", [True, False])
async def test_calls_that_share_an_id_get_their_own_results(
    server: FakeServer, tmp_path: Path, model: str, same_message: bool
) -> None:
    ids = ["call_1|fc_1", "call_1|fc_2", "call_1"]
    author = {"api": "openai-responses", "provider": "openai", "model": "gpt-6-luna"}
    results = [result(id_, text(id_)) for id_ in ids]
    if same_message:
        entries = [answer(*map(call, ids), stop="toolUse", **author), *results[::-1]]
    else:
        entries = []
        for id_, output in zip(ids, results, strict=True):
            entries += [answer(call(id_), stop="toolUse", **author), output]
    path = import_session(write(tmp_path / "source.jsonl", user("Hi"), *entries))
    if model == LUNA:
        server.reply(*responses_reply(responses_message("msg_1", "Sure")))
    elif model == "local/m":
        server.reply(*openai_reply("Sure"))
    else:
        server.reply(*anthropic_reply("Sure"))
    await talk("Go on", file=path, **openai_options(server) | {"model": model})
    assert read(path)[-1]["message"]["stopReason"] == "stop"
    body = server.requests[-1].body
    messages = body["messages"] if "messages" in body else as_chat(body["input"])
    called: list[str] = []
    outputs: dict[str, str] = {}
    for message in messages:
        blocks = message["content"] if isinstance(message.get("content"), list) else []
        called += [c["id"] for c in message.get("tool_calls") or []]
        called += [b["id"] for b in blocks if b["type"] == "tool_use"]
        if message["role"] == "tool":
            outputs[message["tool_call_id"]] = message["content"]
        for block in blocks:
            if block["type"] == "tool_result":
                outputs[block["tool_use_id"]] = block["content"]
    assert len(set(called)) == 3
    assert [outputs[id_] for id_ in called] == ids


@pytest.mark.parametrize("model", ["anthropic/claude-opus-5-6", LUNA])
async def test_call_id_that_the_api_refuses_is_replaced(
    server: FakeServer, tmp_path: Path, model: str
) -> None:
    """Also if the file says that the same model gave it."""
    provider, id_ = model.split("/")
    api = "openai-responses" if model == LUNA else "anthropic-messages"
    author = {"api": api, "provider": provider, "model": id_}
    bad = ["a b", "ä", "x" * 65]
    entries = [answer(*map(call, bad), stop="toolUse", **author)]
    entries += [result(id_, text("ok")) for id_ in bad]
    path = import_session(write(tmp_path / "source.jsonl", user("Hi"), *entries))
    if model == LUNA:
        server.reply(*responses_reply(responses_message("msg_1", "Sure")))
    else:
        server.reply(*anthropic_reply("Sure"))
    await talk("Go on", file=path, **openai_options(server) | {"model": model})
    assert read(path)[-1]["message"].get("errorMessage") is None
    body = json.dumps(server.requests[-1].body, ensure_ascii=False)
    assert not any(f'"{id_}"' in body for id_ in bad)


async def test_removed_section_is_not_sent_to_the_responses_api(
    server: FakeServer, tmp_path: Path
) -> None:
    def system(sections: dict[str, str | None]) -> Entry:
        message = {"role": "system", "content": "", "sections": sections}
        return {"type": "message", "message": message}

    source = write(
        *(tmp_path / "pi.jsonl", system({"old": "Old"}), user("Hi")),
        system({"old": None, "never": None}),
    )
    server.reply(*responses_reply(responses_message("msg_1", "Sure")))
    path = import_session(source)
    await talk("Go on", file=path, **openai_options(server))
    assert read(path)[-1]["message"]["stopReason"] == "stop"
    prompt = server.requests[-1].body["input"][0]["content"]
    assert prompt.startswith("You are a coding assistant")
    assert "Old" not in prompt


async def test_nonsense_in_entries_does_no_harm(
    server: FakeServer, tmp_path: Path
) -> None:
    values: list[object] = [None, 5, "x", [], [5], {}, {"a": 1}, 10**400]
    entries: list[Entry] = []
    for value in values:
        entries += [
            {"type": "message", "message": value},
            user(value),
            answer(text("x"), usage=value, stopReason=value, timestamp=value),
            {"type": "message", "message": {"role": "system", "sections": value}},
            {"type": "message", "message": {"role": "system", "toolsAdded": value}},
            {"type": "message", "message": {"role": "bashExecution", "output": value}},
            {"type": "context_edit", "targetId": value, "replacement": value},
            {"type": "custom_message", "content": value, "timestamp": value},
            {"type": "session_info", "name": value},
            {"type": "usage", "usage": {"input": value, "cost": value}},
            {"type": "compaction", "firstKeptEntryId": value, "systemMessage": value},
            {"type": value},
        ]
    entries += [user("Hi"), {"type": "model_change", "provider": 5, "modelId": []}]
    source = write(tmp_path / "pi.jsonl", *entries)
    messages = await ask(server, source, model="claude-opus-5-6")
    assert messages[-2:] == [("user", "Hi"), ("user", "Go on")]


# Extensions


def winking(pi: ExtensionAPI) -> None:
    def wink() -> ToolResult:
        """Wink."""
        return {"content": [{"type": "text", "text": "Done"}], "usage": SPENT}

    pi.register_tool(wink, prompt_snippet="Wink", prompt_guidelines=["Wink twice"])


async def test_extension_that_is_gone_takes_its_tools_and_prompt_along(
    server: FakeServer, tmp_path: Path, pi: tuple[Path, Path]
) -> None:
    server.reply(*anthropic_tools(("wink", {})))
    server.reply(*anthropic_reply("One"))
    async with await create_agent_session(extensions=[winking]) as session:
        await session.prompt("a")
        usage, path = session.usage, session.session_file
    assert path
    assert "Wink twice" in server.requests[-1].body["system"]
    before = read(path)

    # The model calls it again, because it can still see that it did.
    server.reply(*anthropic_tools(("wink", {}), first_id=1))
    server.reply(*anthropic_reply("Two"))
    async with await create_agent_session(session_file=path) as session:
        # What the tool spent counts as well.
        assert session.usage == usage
        assert usage["cost"]["total"] > 0.5
        await session.prompt("b")
    for request in server.requests[-2:]:
        assert [tool["name"] for tool in request.body["tools"]] == TOOLS
        assert "ink" not in request.body["system"]
    (gone,) = server.requests[-1].body["messages"][-1]["content"]
    assert gone["is_error"]
    assert gone["content"].startswith("Tool wink not found. Available tools: read,")

    change, *others = [entry["message"] for entry in read(path)[len(before) :]]
    assert change["toolsRemoved"] == [{"name": "wink"}]
    assert "toolsAdded" not in change
    assert set(change["sections"]) == {"tools", "rules"}
    assert [message["role"] for message in others] == [
        *("user", "assistant", "toolResult", "assistant")
    ]

    # Pi reads the same out of it, and tells the model that the tool is gone.
    copy = tmp_path / "copy.jsonl"
    shutil.copy(path, copy)
    server.reply(*anthropic_reply("Welcome"))
    args = (*pi, tmp_path / "project", server, "--session", str(copy), "-p", "Pi")
    assert await asyncio.to_thread(run_pi, *args) == "Welcome\n"
    messages = server.requests[-1].body["messages"]
    removed = {"type": "tool_reference", "name": "wink"}
    assert {"type": "tool_removal", "tool": removed} in [
        block
        for message in messages
        if message["role"] == "system"
        for block in message["content"]
    ]

    server.reply(*anthropic_reply("Three"))
    await talk("c", file=path, extensions=[winking])
    assert "wink" in [tool["name"] for tool in server.requests[-1].body["tools"]]
    assert "Wink twice" in server.requests[-1].body["system"]


@pytest.mark.parametrize("model", ["local/m", LUNA])
async def test_other_models_go_on_without_an_extension(
    server: FakeServer, model: str
) -> None:
    server.reply(*anthropic_tools(("wink", {})))
    server.reply(*anthropic_reply("One"))
    path = await talk("a", extensions=[winking])
    if model == LUNA:
        call = responses_call("fc_1", "call_a", "wink", "{}")
        server.reply(*responses_reply(call))
        server.reply(*responses_reply(responses_message("msg_1", "Two")))
    else:
        server.reply(*openai_tools([openai_call("wink", "{}", index=0, id="call_a")]))
        server.reply(*openai_reply("Two"))
    await talk("b", file=path, **openai_options(server) | {"model": model})
    assert read(path)[-1]["message"]["stopReason"] == "stop"
    body = json.dumps(server.requests[-1].body)
    assert "Tool wink not found" in body
    assert "Wink twice" not in body


# Interrupting


@SIGNALS
@pytest.mark.parametrize("option", ["--resume", "--fork"])
def test_signal_ends_a_command_that_waits_for_a_choice(
    server: FakeServer, option: str, number: signal.Signals, status: int
) -> None:
    server.reply(*anthropic_reply("One"))
    assert run("-p", "a").returncode == 0
    (info,) = list_sessions()
    before = info.path.read_bytes()
    args = [option, *([info.id] if option == "--fork" else [])]
    with started(PPI, *args, "-p", "b", stdin=subprocess.PIPE) as process:
        assert process.stderr
        shown = b""
        while not shown.endswith(b"Number of the "):
            shown += process.stderr.read(1)
            assert len(shown) < 1000
        process.send_signal(number)
        _, errors = process.communicate(timeout=10)
    # Nothing has begun that could be cleaned up.
    assert process.returncode == -number
    assert errors == b""
    assert list(info.path.parent.iterdir()) == [info.path]
    assert info.path.read_bytes() == before


@pytest.mark.parametrize("option", ["--import", "--fork"])
@pytest.mark.parametrize("how", ["waits", "hangs"])
def test_interrupt_before_the_prompt_leaves_no_copy(
    server: FakeServer, tmp_path: Path, option: str, how: str
) -> None:
    wait = "await asyncio.sleep(60)" if how == "waits" else "time.sleep(60)"
    Path("slow.py").write_text(
        "import asyncio, sys, time\n\n"
        f"async def extension(pi):\n    print('loading', flush=True)\n    {wait}\n",
        encoding="utf-8",
    )
    source = write(tmp_path / "pi.jsonl", user("Hi"), answer(text("Hello")))
    args = [option, source, "-e", "slow.py", "-p", "b"]
    # Only `--fork` asks something. With the other one, a pipe would be for the prompt.
    stdin = subprocess.PIPE if option == "--fork" else subprocess.DEVNULL
    with started(PPI, *args, stdin=stdin) as process:
        assert process.stderr
        if process.stdin:
            process.stdin.write(b"2\n")
            process.stdin.flush()
        while b"loading" not in (shown := process.stderr.readline()):
            assert shown
        # It is there while the extension loads.
        assert len(list(list_sessions())) == 1
        process.send_signal(signal.SIGINT)
        if how == "hangs":
            time.sleep(0.1)
            process.send_signal(signal.SIGINT)
        assert process.communicate(timeout=10) == (b"", b"")
    assert process.returncode == -signal.SIGINT
    assert not list((tmp_path / "home").rglob("*.jsonl"))
    assert server.requests == []


@SIGNALS
def test_interrupted_copy_stays_and_goes_on(
    server: FakeServer, tmp_path: Path, number: signal.Signals, status: int
) -> None:
    source = write(tmp_path / "pi.jsonl", user("Hi"), answer(text("Hello")))
    server.reply(*anthropic_reply("Hel", Barrier(), "lo"))
    with started(PPI, "--import", source, "-p", "b") as process:
        assert process.stdout
        assert os.read(process.stdout.fileno(), 100) == b"Hel"
        process.send_signal(number)
        assert process.communicate(timeout=10) == (b"\n", b"")
    assert process.returncode == status
    (info,) = list_sessions()
    assert read(info.path)[-1]["message"]["stopReason"] == "aborted"
    server.reply(*anthropic_reply("Two"))
    assert run("-c", "-p", "c").stdout == "Two\n"
    assert conversation(server) == [
        *(("user", "Hi"), ("assistant", "Hello"), ("user", "b"), ("user", "c"))
    ]


# Damage, and others who write


async def test_half_written_last_line_stays_and_harms_nothing(
    server: FakeServer,
) -> None:
    server.reply(*anthropic_reply("One"))
    path = await talk("a")
    with path.open("ab") as file:
        file.write(b'{"type":"message","id":"12')
    before = path.read_bytes()
    server.reply(*anthropic_reply("Two"))
    await talk("b", file=path)
    assert path.read_bytes().startswith(before + b"\n")
    server.reply(*anthropic_reply("Three"))
    await talk("c", file=path)
    assert conversation(server) == [
        *(("user", "a"), ("assistant", "One"), ("user", "b"), ("assistant", "Two")),
        ("user", "c"),
    ]


@pytest.mark.parametrize(
    ("end", "lost"),
    [
        *((b"", 0), (b'{"type":"me', 0), (b'{"type":"me\n', 1)),
        *((b'{"type":"me\n{"ty', 2), (b'{"type":"me\n\n{"ty\n', 2)),
    ],
)
@pytest.mark.parametrize("option", ["-c", "--import"])
async def test_unreadable_end_is_reported(
    server: FakeServer, tmp_path: Path, end: bytes, lost: int, option: str
) -> None:
    server.reply(*anthropic_reply("One"))
    path = await talk("a")
    with path.open("ab") as file:
        file.write(end)
    args = [option]
    if option == "--import":
        path = path.rename(tmp_path / "moved.jsonl")
        args.append(str(path))
    before = path.read_bytes()
    server.reply(*anthropic_reply("Two"))
    done = run(*args, "-p", "b")
    assert (done.returncode, done.stdout) == (0, "Two\n")
    assert ("cannot be read" in done.stderr) == bool(lost)
    if lost:
        assert f"the last {lost} " in done.stderr
    assert path.read_bytes().startswith(before)
    # It is said once: from now on something readable follows.
    server.reply(*anthropic_reply("Three"))
    assert run("-c", "-p", "c").stderr == ""


async def test_missing_last_newline_is_added(server: FakeServer) -> None:
    server.reply(*anthropic_reply("One"))
    path = await talk("a")
    path.write_bytes(path.read_bytes().removesuffix(b"\n"))
    server.reply(*anthropic_reply("Two"))
    await talk("b", file=path)
    assert len(read(path)) == 8
    assert len(conversation(server)) == 3


async def test_damage_in_the_middle_is_not_passed_over(server: FakeServer) -> None:
    for reply in ("One", "Two"):
        server.reply(*anthropic_reply(reply))
    path = await talk("a", "b")
    lines = path.read_bytes().split(b"\n")
    lines[6] = lines[6][:40]
    path.write_bytes(b"\n".join(lines))
    before = path.read_bytes()
    with pytest.raises(SessionFileError, match="damaged"):
        await create_agent_session(session_file=path)
    with pytest.raises(SessionFileError, match="damaged"):
        import_session(path)
    with pytest.raises(SessionFileError, match="damaged"):
        fork_session(path)
    first, last = session_info(path).user_messages
    with pytest.raises(SessionFileError, match="damaged"):
        fork_session(path, last)
    assert len(read(fork_session(path, first))) == 4
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        ("", "not a session"),
        ('{"type":"message","id":"a"}\n', "not a session"),
        ('{"type":"session","version":3}\n', "not a session"),
        ("[" * 100_000, "not a session"),
        ('{"type":"session","version":4,"id":"a"}\n', "version 4.*Update ppi"),
        ('{"type":"session","version":"x","id":"a"}\n', "version 'x'"),
        (
            '{"type":"session","version":3,"id":"a"}\n'
            '{"type":"x","id":"b","parentId":"c"}\n'
            '{"type":"x","id":"c","parentId":"b"}\n',
            "damaged",
        ),
    ],
)
async def test_file_that_cannot_be_continued_is_left_alone(
    server: FakeServer, tmp_path: Path, data: str, reason: str
) -> None:
    data = data.replace('"id":"a"', f'"id":"a","cwd":{json.dumps(os.getcwd())}')
    path = import_session(write(tmp_path / "pi.jsonl", user("Hi")))
    path.write_text(data, encoding="utf-8")
    with pytest.raises(SessionFileError, match=reason):
        await create_agent_session(session_file=path)
    with pytest.raises(SessionFileError, match=reason):
        import_session(path)
    assert path.read_text(encoding="utf-8") == data
    assert list(path.parent.iterdir()) == [path]
    if "version" in reason:
        # The latest session is not passed over for an older one.
        failed = run("--continue", "-p", "Hi")
        assert (failed.returncode, len(server.requests)) == (1, 0)


def test_session_in_use_cannot_be_continued_by_another(server: FakeServer) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    with subprocess.Popen([PPI, "-p", "Hi"], stdout=subprocess.DEVNULL) as process:
        assert barrier.reached.wait(10)
        (info,) = list_sessions()
        before = info.path.read_bytes()
        refused = run("--continue", "-p", "Me too")
        assert (refused.returncode, refused.stdout) == (1, "")
        assert "already open" in refused.stderr
        with pytest.raises(SessionFileError, match="already open"):
            asyncio.run(create_agent_session(session_file=info.path))
        assert info.path.read_bytes() == before
        barrier.release()
    assert process.returncode == 0
    assert len(server.requests) == 1
    server.reply(*anthropic_reply("Yes"))
    assert run("--continue", "-p", "Now?").stdout == "Yes\n"


async def test_close_lets_go_of_the_session(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session() as session:
        await session.prompt("Hi")
        path = session.session_file
        with pytest.raises(SessionFileError, match="already open"):
            await create_agent_session(session_file=path)
    with pytest.raises(ModelNotFoundError):
        await create_agent_session(session_file=path, model="x/y")

    def refuse(error: ExtensionError) -> None:
        raise error

    with pytest.raises(ExtensionError):
        await create_agent_session(
            session_file=path, extensions=["gone.py"], on_extension_error=refuse
        )
    async with await create_agent_session(session_file=path):
        pass


async def test_background_process_does_not_keep_the_session(
    server: FakeServer,
) -> None:
    command = "sleep 30 > /dev/null 2>&1 & echo $!"
    server.reply(*anthropic_tools(("bash", {"command": command})))
    server.reply(*anthropic_reply("Started"))
    path = await talk("Hi")
    try:
        async with await create_agent_session(session_file=path):
            pass
    finally:
        started = read(path)[-2]["message"]["content"][0]["text"]
        os.kill(int(started), 15)


@pytest.mark.parametrize("how", ["append", "replace"])
async def test_change_by_another_program_is_noticed(
    server: FakeServer, how: str
) -> None:
    """Pi does not know about the lock."""
    server.reply(*anthropic_reply("One"))
    async with await create_agent_session() as session:
        await session.prompt("a")
        path = session.session_file
        assert path
        if how == "append":
            leaf = read(path)[-1]["id"]
            entry = {"id": "pi1", "parentId": leaf, **user("From pi")}
            with path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry) + "\n")
        else:
            copy = path.with_name("copy")
            shutil.copy(path, copy)
            copy.replace(path)
        before = path.read_bytes()
        with pytest.raises(SessionFileError, match="Another program"):
            await session.prompt("b")
    assert path.read_bytes() == before
    assert len(server.requests) == 1
    server.reply(*anthropic_reply("Two"))
    await talk("c", file=path)
    assert (("user", "From pi") in conversation(server)) == (how == "append")


async def test_resumed_session_must_be_saved(server: FakeServer) -> None:
    server.reply(*anthropic_reply("One"))
    path = await talk("a")
    with pytest.raises(PpiError, match="persist=True"):
        await create_agent_session(session_file=path, persist=False)
    assert run("-c", "--no-session", "-p", "b").returncode == 2


# The real pi


@pytest.mark.parametrize("fixture", ["text", "tool"])
async def test_pi_and_ppi_take_turns(
    server: FakeServer, tmp_path: Path, pi: tuple[Path, Path], fixture: str
) -> None:
    project = tmp_path / "project"
    recorded = (FIXTURES / f"{fixture}.jsonl").read_text(encoding="utf-8")
    source = tmp_path / "pi.jsonl"
    source.write_text(
        recorded.replace("/private/tmp/ppi-fixtures/project", os.getcwd()),
        encoding="utf-8",
    )
    original = source.read_bytes()
    before = await ask(server, source)
    assert (before[0], before[-1]) == (("user", "Hi"), ("user", "Go on"))
    system = server.requests[-1].body["system"]
    assert "running inside ppi" in system
    assert "running inside pi," not in system
    assert "docs" not in system
    assert source.read_bytes() == original

    (imported,) = list_sessions()
    ids = list(imported.user_messages)
    paths = [imported.path, fork_session(imported.path, ids[1])]
    for path in paths:
        ours = path.read_bytes()
        copy = tmp_path / "copy.jsonl"
        copy.write_bytes(ours)
        server.reply(*anthropic_reply("Welcome"))
        args = (*pi, project, server, "--session", str(copy), "-p", "Pi here")
        assert await asyncio.to_thread(run_pi, *args) == "Welcome\n"
        assert copy.read_bytes().startswith(ours)
        theirs = [turn for turn in conversation(server) if turn[0] != "system"]
        assert theirs[-1] == ("user", "Pi here")
        texts = [t[1] for t in theirs if t[0] == "user" and isinstance(t[1], str)]
        whole = path == imported.path
        assert texts == ["Hi", *(["More", "Go on"] if whole else []), "Pi here"]

        again = await ask(server, copy)
        assert again[: len(theirs)] == theirs
        assert again[len(theirs) :] == [("assistant", "Welcome"), ("user", "Go on")]
        assert server.requests[-1].body["system"] == system
