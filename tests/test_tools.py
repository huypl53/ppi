import asyncio
import json
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path

import httpx
import pytest
from fake_server import (
    MESSAGE_START,
    FakeServer,
    anthropic_block,
    anthropic_reply,
    anthropic_stop,
    anthropic_tools,
)
from test_cli import PPI, run

from ppi import (
    AgentEvent,
    SessionClosedError,
    ToolResultMessage,
    create_agent_session,
)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return (tmp_path / "project").resolve()


async def call(
    server: FakeServer, *calls: tuple[str, dict[str, object] | str]
) -> list[ToolResultMessage]:
    """Let the model make these calls in one reply, and return their results."""
    server.reply(*anthropic_tools(*calls))
    server.reply(*anthropic_reply("Done"))
    async with await create_agent_session(persist=False) as session:
        await session.prompt("Go")
        assert session.last_assistant_text == "Done"
        return [m for m in session.messages if m["role"] == "toolResult"]


def text(result: ToolResultMessage) -> str:
    (block,) = result["content"]
    assert block["type"] == "text"
    return block["text"]


async def test_model_reads_a_file_and_goes_on(
    server: FakeServer, project: Path
) -> None:
    (project / "notes.txt").write_text("Buy milk\n", encoding="utf-8")
    (result,) = await call(server, ("read", {"path": "notes.txt"}))
    assert text(result) == "Buy milk\n"
    assert not result["isError"]
    assert server.requests[1].body["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Go"}]},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_0",
                    "name": "read",
                    "input": {"path": "notes.txt"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_0",
                    "content": "Buy milk\n",
                    "is_error": False,
                }
            ],
        },
    ]


async def test_shell_output_and_failure_reach_the_model(
    server: FakeServer, project: Path
) -> None:
    done, failed, silent, killed = await call(
        server,
        ("bash", {"command": "pwd; echo oops >&2"}),
        ("bash", {"command": "echo half; exit 3"}),
        ("bash", {"command": "true"}),
        ("bash", {"command": "kill -9 $$"}),
    )
    assert (text(done), done["isError"]) == (f"{project}\noops\n", False)
    assert text(failed) == "half\n\n\nCommand exited with code 3"
    assert failed["isError"]
    assert (text(silent), silent["isError"]) == ("(no output)", False)
    assert text(killed) == "(no output)\n\nCommand exited with code 137"


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("grep", {}, "Tool grep not found. Available tools: read, bash, edit, write"),
        ("read", {}, "'path' is a required property"),
        ("read", {"path": 5}, "path: 5 is not of type 'string'"),
        # As the model wrote it, and not as \u escapes.
        ("read", {"file": "Đọc quy định"}, '{"file": "Đọc quy định"}'),
        ("read", {"path": "a", "offset": True}, "offset: True is not of type 'number'"),
        ("read", '{"path": "notes', "Received arguments:\n"),
        ("read", '["notes.txt"]', "must be a JSON object"),
        ("read", '{"path": "a", "offset": 1e999}', "1e999 is not a number"),
        ("read", {"path": "gone.txt"}, "No such file or directory"),
        ("read", {"path": "."}, "is not a regular file"),
        ("read", {"path": "notes.txt", "limit": -1}, "Invalid limit"),
        ("read", {"path": "notes.txt", "offset": 9}, "beyond end of file (2 lines"),
        (
            "read",
            {"path": "notes.txt", "limit": "two"},
            "limit: 'two' is not of type 'number'",
        ),
        ("read", {"path": "notes.txt", "limit": "true"}, "limit: 'true' is not"),
        ("bash", {"command": "true", "timeout": 0}, "Invalid timeout"),
        ("bash", {"command": "true", "timeout": "NaN"}, "timeout: 'NaN' is not"),
        (
            "bash",
            {"command": "true", "timeout": 2_147_484},
            "Invalid timeout: maximum is 2147483.647 seconds",
        ),
        (
            "bash",
            {"command": "true", "timeout": 10**400},
            "Invalid timeout: maximum is 2147483.647 seconds",
        ),
        ("bash", {"command": "a\0b"}, "null byte"),
    ],
)
async def test_failures_go_back_to_the_model(
    server: FakeServer,
    project: Path,
    name: str,
    arguments: dict[str, object] | str,
    expected: str,
) -> None:
    (project / "notes.txt").write_text("Buy milk\n", encoding="utf-8")
    (result,) = await call(server, (name, arguments))
    assert expected in text(result)
    assert result["isError"]
    (block,) = server.requests[1].body["messages"][-1]["content"]
    assert (block["content"], block["is_error"]) == (text(result), True)


async def test_arguments_that_are_not_text_are_an_error_result(
    server: FakeServer,
) -> None:
    server.reply(
        MESSAGE_START,
        *anthropic_block(
            0,
            {"type": "tool_use", "id": "toolu_0", "name": "read", "input": {}},
            {"type": "input_json_delta", "partial_json": None},
        ),
        *anthropic_stop("tool_use"),
    )
    server.reply(*anthropic_reply("Done"))
    async with await create_agent_session(persist=False) as session:
        await session.prompt("Go")
        (result,) = [m for m in session.messages if m["role"] == "toolResult"]
    assert result["isError"]
    assert "Invalid arguments" in text(result)


async def test_tool_name_that_is_not_text_is_an_error_result(
    server: FakeServer,
) -> None:
    server.reply(
        MESSAGE_START,
        *anthropic_block(
            0, {"type": "tool_use", "id": "toolu_0", "name": ["read"], "input": {}}
        ),
        *anthropic_stop("tool_use"),
    )
    server.reply(*anthropic_reply("Done"))
    async with await create_agent_session(persist=False) as session:
        await session.prompt("Go")
        (result,) = [m for m in session.messages if m["role"] == "toolResult"]
    assert result["isError"]
    assert "not found. Available tools" in text(result)


def refuse(constant: str) -> None:
    raise AssertionError(f"pi cannot read {constant}")


@pytest.mark.parametrize("where", ["start", "delta"])
async def test_arguments_that_json_cannot_hold_are_error_results(
    server: FakeServer, where: str
) -> None:
    # Python gives up on lists nested about 10,000 deep, a little earlier or later
    # depending on what is around them.
    inputs = [
        *('{"path": NaN}', '{"path": "a", "offset": -Infinity}', '{"path": 1e999}'),
        *(
            f'{{"path": {"[" * depth}{"]" * depth}}}'
            for depth in (
                (2_000, 9_980, 9_985, 9_990) if where == "delta" else (2_000,)
            )
        ),
    ]
    for input_ in inputs:
        block = {"type": "tool_use", "id": "toolu_0", "name": "read", "input": {}}
        if where == "start":
            parts = [
                str(part).replace('"input": {}', f'"input": {input_}')
                for part in anthropic_block(0, block)
            ]
        else:
            delta = {"type": "input_json_delta", "partial_json": input_}
            parts = anthropic_block(0, block, delta)
        server.reply(MESSAGE_START, *parts, *anthropic_stop("tool_use"))
    server.reply(*anthropic_reply("Done"))
    async with await create_agent_session() as session:
        await session.prompt("Go")
        assert session.last_assistant_text == "Done"
        errors = [m["isError"] for m in session.messages if m["role"] == "toolResult"]
    assert errors == [True] * len(inputs)
    assert session.session_file
    for line in session.session_file.read_bytes().splitlines():
        json.loads(line, parse_constant=refuse)


async def test_input_of_an_unknown_block_does_not_touch_the_call_before_it(
    server: FakeServer, project: Path
) -> None:
    (project / "notes.txt").write_text("Buy milk\n", encoding="utf-8")
    call_ = {"type": "tool_use", "id": "toolu_0", "name": "read"}
    server.reply(
        MESSAGE_START,
        *anthropic_block(0, {**call_, "input": {"path": "notes.txt"}}),
        *anthropic_block(1, {"type": "future_block", "input": {"path": "gone.txt"}}),
        *anthropic_stop("tool_use"),
    )
    server.reply(*anthropic_reply("Done"))
    async with await create_agent_session(persist=False) as session:
        await session.prompt("Go")
        (result,) = [m for m in session.messages if m["role"] == "toolResult"]
    assert text(result) == "Buy milk\n"


async def test_reply_too_deep_to_read_is_a_failed_answer(server: FakeServer) -> None:
    block = {"type": "tool_use", "id": "toolu_0", "name": "read", "input": {}}
    # Python 3.15 on Linux can read 20,000 levels, so go far beyond any stack.
    deep = f'"input": {{"path": {"[" * 200_000}{"]" * 200_000}}}'
    parts = [str(p).replace('"input": {}', deep) for p in anthropic_block(0, block)]
    server.reply(MESSAGE_START, *parts, *anthropic_stop("tool_use"))
    async with await create_agent_session() as session:
        await session.prompt("Go")
        answer = session.messages[-1]
    assert answer["role"] == "assistant"
    assert "unexpected response" in answer.get("errorMessage", "")


async def test_number_may_be_sent_as_text(server: FakeServer, project: Path) -> None:
    (project / "notes.txt").write_text("a\nb\nc", encoding="utf-8")
    range_, late = await call(
        server,
        ("read", {"path": "notes.txt", "offset": "2", "limit": "1.0"}),
        ("bash", {"command": "sleep 100", "timeout": "0.1"}),
    )
    assert text(range_).startswith("b\n\n[1 more lines")
    assert text(late) == "Command timed out after 0.1 seconds"


async def test_hint_for_a_long_line_works_from_the_home_directory(
    server: FakeServer, tmp_path: Path
) -> None:
    (tmp_path / "home" / "one line.txt").write_text("x" * 60_000, encoding="utf-8")
    (result,) = await call(server, ("read", {"path": "~/one line.txt"}))
    command = text(result).split("Use bash: ")[1].removesuffix("]")
    (shown,) = await call(server, ("bash", {"command": command}))
    assert text(shown) == "x" * 50 * 1024


async def test_optional_argument_may_be_null(server: FakeServer, project: Path) -> None:
    (project / "notes.txt").write_text("Buy milk\n", encoding="utf-8")
    (result,) = await call(server, ("read", {"path": "notes.txt", "limit": None}))
    assert text(result) == "Buy milk\n"


async def test_reply_cut_off_by_the_length_limit_runs_nothing(
    server: FakeServer, project: Path
) -> None:
    server.reply(
        *anthropic_tools(
            ("bash", {"command": "touch ran"}),
            ("bash", '{"command": "touch r'),
            stop_reason="max_tokens",
        )
    )
    server.reply(*anthropic_reply("Sorry"))
    async with await create_agent_session(persist=False) as session:
        await session.prompt("Go")
        results = [m for m in session.messages if m["role"] == "toolResult"]
        assert session.last_assistant_text == "Sorry"
    assert len(results) == 2
    for result in results:
        assert result["isError"]
        assert "output token limit" in text(result)
        assert "durationMs" not in result
    assert not (project / "ran").exists()


async def test_calls_run_together_and_are_recorded_in_order(
    server: FakeServer, project: Path
) -> None:
    os.mkfifo(project / "fifo")
    events: list[str] = []

    def listener(event: AgentEvent) -> None:
        kind = event["type"]
        if (
            event["type"] == "tool_execution_start"
            or event["type"] == "tool_execution_end"
        ):
            events.append(f"{kind} {event['toolCallId']}")
        elif event["type"] == "message_end":
            message = event["message"]
            if message["role"] == "toolResult":
                events.append(f"recorded {message['toolCallId']}")
        elif event["type"] == "turn_end":
            events.append(f"{kind} {[r['toolCallId'] for r in event['toolResults']]}")
        elif event["type"] == "turn_start":
            events.append(kind)

    # The first call cannot finish before the second one runs.
    server.reply(
        *anthropic_tools(
            ("bash", {"command": "cat fifo", "timeout": 10}),
            ("bash", {"command": "echo hello > fifo", "timeout": 10}),
            ("read", {}),
        )
    )
    server.reply(*anthropic_reply("Done"))
    async with await create_agent_session() as session:
        session.subscribe(listener)
        await session.prompt("Go")
        results = [m for m in session.messages if m["role"] == "toolResult"]
    assert text(results[0]) == "hello\n"
    ends = [event for event in events if event.startswith("tool_execution_end")]
    assert ends[0] == "tool_execution_end toolu_2"
    assert sorted(ends) == [f"tool_execution_end toolu_{i}" for i in range(3)]
    assert [event for event in events if event not in ends] == [
        "turn_start",
        *(f"tool_execution_start toolu_{i}" for i in range(3)),
        *(f"recorded toolu_{i}" for i in range(3)),
        "turn_end ['toolu_0', 'toolu_1', 'toolu_2']",
        "turn_start",
        "turn_end []",
    ]


def numbered(first: int, last: int) -> str:
    return "\n".join(str(number) for number in range(first, last + 1))


async def test_read_shows_a_range_and_says_what_is_left(
    server: FakeServer, project: Path
) -> None:
    (project / "long.txt").write_text(numbered(1, 5000) + "\n", encoding="utf-8")
    (project / "exact.txt").write_text(numbered(1, 2000) + "\n", encoding="utf-8")
    (project / "wide.txt").write_text(f"{'é' * 500}\n" * 100, encoding="utf-8")
    (project / "one line.txt").write_text("x" * 60_000, encoding="utf-8")
    (project / "empty.txt").write_text("", encoding="utf-8")
    head, middle, end, exact, wide, one_line, empty = await call(
        server,
        ("read", {"path": "long.txt"}),
        ("read", {"path": "long.txt", "offset": 3, "limit": 2}),
        ("read", {"path": "long.txt", "offset": 5000}),
        ("read", {"path": "exact.txt"}),
        ("read", {"path": "wide.txt"}),
        ("read", {"path": "one line.txt"}),
        ("read", {"path": "empty.txt"}),
    )
    assert text(head) == (
        numbered(1, 2000)
        + "\n\n[Showing lines 1-2000 of 5001. Use offset=2001 to continue.]"
    )
    assert text(middle) == (
        "3\n4\n\n[4997 more lines in file. Use offset=5 to continue.]"
    )
    assert text(end) == "5000\n"
    assert text(exact) == numbered(1, 2000) + "\n"
    # 1001 bytes per line, and 50 KB are 51200.
    assert text(wide) == (
        "\n".join(["é" * 500] * 51) + "\n\n[Showing lines 1-51 of 101 (50.0KB limit). "
        "Use offset=52 to continue.]"
    )
    assert text(one_line) == (
        "[Line 1 is 58.6KB, exceeds 50.0KB limit. "
        f"Use bash: sed -n '1p' '{project}/one line.txt' | head -c 51200]"
    )
    assert text(empty) == ""


def private_bytes(path: Path) -> bytes:
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    return path.read_bytes()


async def test_long_shell_output_keeps_the_end_and_a_full_copy(
    server: FakeServer,
) -> None:
    lines, wide, one_line, fits = await call(
        server,
        ("bash", {"command": "seq 5000; exit 1"}),
        ("bash", {"command": "yes $(printf %01000d 7) | head -100"}),
        ("bash", {"command": "printf %060000d 7; echo; echo"}),
        ("bash", {"command": "seq 2000"}),
    )
    shown, notice = text(lines).split("\n\n[")
    assert shown == numbered(3001, 5000)
    match = re.fullmatch(
        r"Showing lines 3001-5000 of 5000. Full output: (.+)\]"
        r"\n\nCommand exited with code 1",
        notice,
    )
    assert match
    assert private_bytes(Path(match[1])).decode() == numbered(1, 5000) + "\n"

    shown, notice = text(wide).split("\n\n[")
    assert shown.split("\n") == ["7".zfill(1000)] * 51
    assert notice.startswith("Showing lines 50-100 of 100 (50.0KB limit). Full output:")

    shown, notice = text(one_line).split("\n\n[")
    assert (len(shown), shown[-2:]) == (50 * 1024, "7\n")
    assert notice.startswith("Showing last 50.0KB of line 1. Full output:")
    assert text(fits) == numbered(1, 2000) + "\n"


async def test_full_copy_holds_the_bytes_as_they_came(server: FakeServer) -> None:
    # The first part is still short, and the second one ends within a character.
    command = (
        r"printf 'caf\351\n'; sleep 0.05; yes $'\377' | head -30000; printf '\303'"
    )
    (result,) = await call(server, ("bash", {"command": command}))
    assert "\ufffd\n\ufffd" in text(result)
    copy = re.search(r"Full output: (.+)\]$", text(result))
    assert copy
    assert private_bytes(Path(copy[1])) == b"caf\xe9\n" + b"\xff\n" * 30_000 + b"\xc3"


async def test_full_copy_that_cannot_be_saved_is_reported(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "gone"))
    (result,) = await call(server, ("bash", {"command": "seq 3000"}))
    assert text(result).startswith("1001\n")
    assert "Could not save the full output: No such file" in text(result)


# Every process of the command holds the pipe open, so the end of the pipe proves that
# all of them are gone. The first line names their process group.
TRACK = "exec 3> alive; echo $$ >&3; "
# These processes ignore every signal that can be ignored.
LINGER = f"trap '' HUP INT TERM; {TRACK}(sleep 100 & sleep 100) & "


class Alive:
    """Follows the processes of one command that starts with TRACK or LINGER."""

    def __init__(self, project: Path) -> None:
        self._path = project / "alive"
        os.mkfifo(self._path)
        self._group = 0
        self._up = threading.Event()
        self._gone = threading.Event()
        threading.Thread(target=self._follow, daemon=True).start()

    def _follow(self) -> None:
        with self._path.open(encoding="utf-8") as pipe:
            self._group = int(pipe.readline())
            self._up.set()
            pipe.read()
            self._gone.set()

    def is_up(self) -> bool:
        return self._up.is_set()

    def is_gone(self) -> bool:
        return self._gone.is_set()

    def wait_until_up(self) -> None:
        assert self._up.wait(10)

    def wait_until_gone(self) -> None:
        assert self._gone.wait(10), "a process of the command is still running"

    def kill(self) -> None:
        if self._up.is_set() and not self._gone.is_set():
            with suppress(ProcessLookupError):
                os.killpg(self._group, signal.SIGKILL)
            self.wait_until_gone()


@pytest.fixture
def alive(project: Path) -> Iterator[Alive]:
    follower = Alive(project)
    yield follower
    follower.kill()


@pytest.mark.parametrize("status", [0, 3])
async def test_background_process_outlives_its_command(
    server: FakeServer, project: Path, alive: Alive, status: int
) -> None:
    os.mkfifo(project / "ask")
    os.mkfifo(project / "answer")
    # It still holds the output of its command, which nobody reads any more: as in pi,
    # writing there ends the writer with SIGPIPE, which the shell reports as 141.
    background = "(read line < ask; (echo lost); echo $line $? > answer) & "
    server.reply(
        *anthropic_tools(("bash", {"command": f"{TRACK}{background}exit {status}"}))
    )
    server.reply(
        *anthropic_tools(
            ("bash", {"command": "echo hi > ask; cat answer", "timeout": 10})
        )
    )
    server.reply(*anthropic_reply("Done"))
    async with await create_agent_session(persist=False) as session:
        await session.prompt("Go")
        first, second = [m for m in session.messages if m["role"] == "toolResult"]
    assert first["isError"] == bool(status)
    assert text(first).startswith("(no output)")
    assert text(second) == "hi 141\n"
    await asyncio.to_thread(alive.wait_until_gone)


SERVER = """
import http.server, socketserver, threading

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"pong\\n")

# Unlike an HTTPServer, it does not look up the name of the computer.
server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
threading.Timer(60, server.shutdown).start()
with open("port", "w") as port:
    print(server.server_address[1], file=port)
server.serve_forever()
"""


def test_command_starts_a_server_and_uses_it_in_the_next_call(
    server: FakeServer, project: Path, tmp_path: Path, alive: Alive
) -> None:
    (project / "server.py").write_text(SERVER, encoding="utf-8")
    os.mkfifo(project / "port")
    start = f"{TRACK}{sys.executable} server.py > log 2>&1 & read port < port; "
    use = "curl -sS http://127.0.0.1:$(cat url)"
    server.reply(
        *anthropic_tools(
            ("bash", {"command": start + "echo $port > url", "timeout": 30})
        )
    )
    server.reply(*anthropic_tools(("bash", {"command": use})))
    server.reply(*anthropic_reply("Done"))
    result = run("-p", "Go")
    assert (result.returncode, result.stdout, result.stderr) == (0, "Done\n", "")
    (path,) = (tmp_path / "home").rglob("*.jsonl")
    entries = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    results = [
        (message["content"][0]["text"], message["isError"])
        for entry in entries
        if (message := entry.get("message")) and message["role"] == "toolResult"
    ]
    log = (project / "log").read_text("utf-8")
    assert results == [("(no output)", False), ("pong\n", False)], log
    # Still there after ppi has ended.
    port = (project / "url").read_text(encoding="utf-8").strip()
    assert httpx.get(f"http://127.0.0.1:{port}").text == "pong\n"


async def test_output_that_follows_the_shell_is_kept(server: FakeServer) -> None:
    command = "echo a > >(read line; echo late $line)"
    (result,) = await call(server, ("bash", {"command": command}))
    assert text(result) == "late a\n"


async def test_timeout_ends_the_whole_command(server: FakeServer, alive: Alive) -> None:
    result, chatty = await call(
        server,
        ("bash", {"command": LINGER + "echo hi; wait", "timeout": 1}),
        # Starts no process for a line: on a busy machine that can take longer than the
        # silence after which the command counts as done.
        ("bash", {"command": "while echo x; do :; done &", "timeout": 0.5}),
    )
    assert text(result) == "hi\n\n\nCommand timed out after 1 seconds"
    assert result["isError"]
    assert "timed out after 0.5 seconds. The shell itself exited with code 0" in text(
        chatty
    )
    await asyncio.to_thread(alive.wait_until_gone)


@pytest.mark.parametrize("how", ["close", "cancel", "listener"])
async def test_ending_a_prompt_early_ends_its_commands(
    server: FakeServer, project: Path, alive: Alive, how: str
) -> None:
    os.mkfifo(project / "go")
    server.reply(
        *anthropic_tools(
            ("bash", {"command": LINGER + "echo > go; wait"}),
            ("bash", {"command": "cat go"}),
        )
    )
    async with await create_agent_session() as session:

        def listener(event: AgentEvent) -> None:
            if event["type"] == "tool_execution_end" and how == "listener":
                raise ZeroDivisionError

        session.subscribe(listener)
        prompt = asyncio.create_task(session.prompt("Go"))
        await asyncio.to_thread(alive.wait_until_up)
        if how == "close":
            await session.close()
        elif how == "cancel":
            prompt.cancel()
        with pytest.raises(
            {
                "close": SessionClosedError,
                "cancel": asyncio.CancelledError,
                "listener": ZeroDivisionError,
            }[how]
        ):
            await prompt
        await asyncio.to_thread(alive.wait_until_gone)


async def test_call_without_a_result_does_not_block_the_next_prompt(
    server: FakeServer, project: Path
) -> None:
    server.reply(*anthropic_tools(("bash", {"command": "touch ran"})))
    server.reply(*anthropic_reply("Fine"))
    async with await create_agent_session() as session:

        def listener(event: AgentEvent) -> None:
            # The answer is recorded by now, and its call has not been looked at.
            if event["type"] == "message_end" and len(session.messages) == 3:
                raise ZeroDivisionError

        unsubscribe = session.subscribe(listener)
        with pytest.raises(ZeroDivisionError):
            await session.prompt("Go")
        unsubscribe()
        assert not (project / "ran").exists()
        await session.prompt("Go on")
        assert session.last_assistant_text == "Fine"
    # The API refuses a conversation in which a call has no result.
    result, prompted = server.requests[1].body["messages"][-2:]
    assert result == {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_0",
                "content": "No result provided",
                "is_error": True,
            }
        ],
    }
    assert prompted["content"] == [{"type": "text", "text": "Go on"}]


@pytest.mark.parametrize(
    ("number", "status"),
    [(signal.SIGINT, -signal.SIGINT), (signal.SIGTERM, 143), (signal.SIGHUP, 129)],
)
def test_signal_to_the_command_ends_its_shell_commands(
    server: FakeServer, alive: Alive, number: signal.Signals, status: int
) -> None:
    server.reply(*anthropic_tools(("bash", {"command": LINGER + "wait"})))
    # Tests started in the background ignore SIGINT, and ppi would inherit that.
    previous = signal.signal(number, signal.SIG_DFL)
    try:
        started = subprocess.Popen([PPI, "-p", "Go"], stderr=subprocess.PIPE)
    finally:
        signal.signal(number, previous)
    with started as process:
        try:
            alive.wait_until_up()
            process.send_signal(number)
            _, errors = process.communicate(timeout=10)
        finally:
            process.kill()
    assert (process.returncode, errors) == (status, b"")
    alive.wait_until_gone()
