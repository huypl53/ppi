"""The built-in extension `check`: a command runs after each `edit` and `write`.

Each test drives the real `ppi -p` against the fake server, and reads what the next
request to the server holds: the model learns of an error from the result of the change
that made it, or, if the command passes, nothing is added.
"""

import json
import os
import signal
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, anthropic_reply, anthropic_tools
from test_builtin import put
from test_cli import PPI, run
from test_guides import examples

NAME = "builtin:check"
GUIDE = "docs/reference/built-in-extensions.md"
COMMANDS = "checkCommands"
TIMEOUT = "checkTimeout"
ON = {"extensions": [NAME], COMMANDS: {"*.py": 'ruff check --quiet "$FILE"'}}
LINES = 300
"""A file of a realistic size, with one wrong line somewhere in the middle."""
BAD = "def broken(:\n    return 1\n"
"""Syntax that `ruff` reports, in the file of the model's edit."""


def settings(server: FakeServer) -> dict[str, Any]:
    """The conftest points the default provider, Anthropic, at the fake server."""
    return {"retry": {"baseDelayMs": 20}}


GOOD = "def fixed():\n    return 1\n"
"""A clean little module, for the tests whose file is not what they look at."""


def turned_on(server: FakeServer, **more: Any) -> Path:
    return put(Path.home() / ".ppi" / "settings.json", settings(server) | ON | more)


TARGET_LINE = 150
"""The line of the file that the edits change, in the middle of the 300."""
TARGET = "def target():\n    return 1\n"
"""What stands there, so that an edit finds its old text exactly once."""


def source(*, wrong_line: int | None = None) -> str:
    """A Python file of LINES lines, each a function; one of them broken if asked.

    Without `wrong_line`, nothing is broken, and line TARGET_LINE is the target.
    """
    lines = []
    for number in range(1, LINES + 1):
        if number == wrong_line:
            lines.append(BAD)
        elif number == TARGET_LINE and wrong_line is None:
            lines.append(TARGET)
        else:
            # Each name once, so that the file is clean for the linter.
            lines.append(f"def fixed_{number}():\n    return 1\n")
    return "".join(lines)


def call(name: str, arguments: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    return (name, arguments)


def edit_of(path: str, old: str, new: str) -> tuple[str, dict[str, Any]]:
    return call("edit", {"path": path, "edits": [{"oldText": old, "newText": new}]})


def write_of(path: str, content: str) -> tuple[str, dict[str, Any]]:
    return call("write", {"path": path, "content": content})


def says(server: FakeServer, *calls: tuple[str, dict[str, Any]], text: str) -> None:
    """The model makes the calls in one answer, and then says `text`."""
    server.reply(*anthropic_tools(*calls))
    server.reply(*anthropic_reply(text))


def tool_results(request: Any) -> list[dict[str, Any]]:
    """The tool results in the messages of a request, as ppi sends them to Anthropic.

    In that format they are blocks of type `tool_result` in messages of the role `user`.
    The tool name is not there, so the results are found by their call in the answer
    before, which `tool_names` gives in the same order.
    """
    found = []
    for message in request.body["messages"]:
        for block in message["content"]:
            if block.get("type") == "tool_result":
                found.append(
                    {
                        "toolCallId": block["tool_use_id"],
                        "text": block["content"],
                        "isError": block["is_error"],
                    }
                )
    calls = {
        block["id"]: block["name"]
        for message in request.body["messages"]
        if message["role"] == "assistant"
        for block in message["content"]
        if block["type"] == "tool_use"
    }
    for result in found:
        result["toolName"] = calls[result["toolCallId"]]
    return found


def saved() -> Path:
    (path,) = (Path.home() / ".ppi" / "sessions").glob("*/*.jsonl")
    return path


# 1 and 2: the error is in the result of the edit that made it, and gone after repair


def test_the_result_of_the_edit_that_breaks_the_file_says_what_the_check_found(
    server: FakeServer,
) -> None:
    turned_on(server)
    Path("big.py").write_text(source(), encoding="utf-8")
    says(
        server,
        edit_of("big.py", TARGET, BAD),
        text="It is broken now",
    )
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (0, "It is broken now\n"), (
        result.stderr
    )
    on_disk = Path("big.py").read_text(encoding="utf-8")
    assert on_disk.count(BAD) == 1 and on_disk == source(wrong_line=TARGET_LINE)
    assert len(on_disk.splitlines()) == LINES * 2
    # The second request holds the result of the edit.
    (found,) = tool_results(server.requests[1])
    assert found["toolName"] == "edit" and found["isError"] is False
    assert found["text"].startswith("Successfully replaced 1 block(s) in big.py.")
    assert 'ruff check --quiet "$FILE"' in found["text"]
    assert "status 1" in found["text"]
    assert "invalid-syntax" in found["text"] or "SyntaxError" in found["text"]
    assert f"big.py:{TARGET_LINE * 2 - 1}:" in found["text"]
    # The session says the same.
    entries = [json.loads(line) for line in saved().read_text().splitlines()]
    (message,) = [
        entry["message"]
        for entry in entries
        if entry["type"] == "message" and entry["message"]["role"] == "toolResult"
    ]
    assert "status 1" in message["content"][0]["text"] and not message["isError"]


def test_the_result_of_the_edit_that_repairs_the_file_has_nothing_added(
    server: FakeServer,
) -> None:
    turned_on(server)
    Path("big.py").write_text(source(wrong_line=150), encoding="utf-8")
    says(
        server,
        edit_of("big.py", BAD, TARGET),
        text="It is whole again",
    )
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (0, "It is whole again\n"), (
        result.stderr
    )
    (found,) = tool_results(server.requests[1])
    assert found["isError"] is False
    assert "ruff" not in found["text"] and "status" not in found["text"]
    assert Path("big.py").read_text(encoding="utf-8") == source()


def test_a_write_is_checked_too(server: FakeServer) -> None:
    turned_on(server)
    says(server, write_of("new.py", source(wrong_line=7)), text="Written")
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Written\n"), result.stderr
    (found,) = tool_results(server.requests[1])
    assert found["toolName"] == "write" and found["isError"] is False
    assert "status 1" in found["text"] and ":13:" in found["text"]


# 3: the path is never in the text of the command


def test_a_file_with_shell_characters_in_its_name_cannot_run_anything(
    server: FakeServer,
) -> None:
    turned_on(server)
    name = "a $(touch hacked) \"b'.py"
    says(server, write_of(name, source(wrong_line=2)), text="Written")
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Written\n"), result.stderr
    assert not Path("hacked").exists()
    (found,) = tool_results(server.requests[1])
    assert "status 1" in found["text"] and ":3:" in found["text"]
    assert Path(name).read_text(encoding="utf-8") == source(wrong_line=2)


def test_the_command_gets_the_absolute_path_in_file(server: FakeServer) -> None:
    turned_on(server, **{COMMANDS: {"*.py": 'printf "%s" "$FILE" > seen; exit 0'}})
    says(server, write_of("sub/ok.py", GOOD), text="Written")
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Written\n"), result.stderr
    assert Path("seen").read_text(encoding="utf-8") == str(Path.cwd() / "sub" / "ok.py")
    (found,) = tool_results(server.requests[1])
    assert found["text"] == "Successfully wrote to sub/ok.py"


# 4: a command that takes too long, and Ctrl-C


PID = Path("sleeper.pid")
"""Where the hanging command writes the PID of the `sleep` it started."""


def hanging() -> str:
    """A command that starts `sleep 60` in the background and waits for it."""
    return f"echo $! > {PID}; sleep 60 & echo $! > {PID}; wait"


def sleeper_alive() -> bool:
    """Whether the `sleep 60` of the hanging command still runs, by the PID it left."""
    try:
        pid = int(PID.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def wait_until(what: Callable[[], bool], seconds: float = 10) -> None:
    deadline = time.monotonic() + seconds
    while not what() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert what(), "it did not happen in time"


def test_a_command_that_hangs_is_stopped_after_the_timeout_with_what_it_started(
    server: FakeServer,
) -> None:
    turned_on(server, **{TIMEOUT: 1, COMMANDS: {"*.py": hanging()}})
    says(server, write_of("slow.py", GOOD), text="Written")
    before = time.monotonic()
    result = run("-p", "Go")
    took = time.monotonic() - before
    assert (result.returncode, result.stdout) == (0, "Written\n"), result.stderr
    assert 0.9 <= took < 20, took
    (found,) = tool_results(server.requests[1])
    assert "was stopped after 1 seconds" in found["text"]
    assert found["isError"] is False
    # The `sleep` it started in the background went with it.
    assert not sleeper_alive()


def test_ctrl_c_stops_the_check_and_what_it_started(server: FakeServer) -> None:
    turned_on(server, **{TIMEOUT: 60, COMMANDS: {"*.py": hanging()}})
    says(server, write_of("slow.py", GOOD), text="Written")
    with subprocess.Popen([PPI, "-p", "Go"], stdin=subprocess.DEVNULL) as process:
        wait_until(sleeper_alive)
        time.sleep(1)
        process.send_signal(signal.SIGINT)
        assert process.wait(10) == -signal.SIGINT
    wait_until(lambda: not sleeper_alive(), seconds=5)
    # The model never got a result of the write, so it was not asked again.
    assert len(server.requests) == 1


# 5: output of 5 MB is shortened


def test_long_output_is_shortened_and_the_session_stays_small(
    server: FakeServer,
) -> None:
    turned_on(
        server,
        **{COMMANDS: {"*.py": 'head -c 5000000 /dev/zero | tr "\\0" x; exit 1'}},
    )
    says(server, write_of("loud.py", GOOD), text="Written")
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Written\n"), result.stderr
    (found,) = tool_results(server.requests[1])
    assert "status 1" in found["text"]
    assert len(found["text"]) < 60_000
    assert saved().stat().st_size < 1_000_000


# Counter-cases


def test_nothing_runs_for_a_failed_edit_a_read_or_a_file_no_pattern_fits(
    server: FakeServer,
) -> None:
    marker = Path("ran")
    turned_on(
        server,
        **{COMMANDS: {"*.py": f'echo edit >> "{marker}"; exit 1', "*.txt": "true"}},
    )
    Path("big.py").write_text(source(), encoding="utf-8")
    says(
        server,
        edit_of("big.py", "this is not in the file", "nope"),
        call("read", {"path": "big.py"}),
        write_of("notes.md", "hello"),
        edit_of("big.py", TARGET, BAD),
        text="Done",
    )
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n"), result.stderr
    found = tool_results(server.requests[1])
    assert [f["isError"] for f in found] == [True, False, False, False]
    assert "status 1" not in found[0]["text"]
    assert "status 1" not in found[1]["text"]
    assert "status 1" not in found[2]["text"]
    assert "status 1" in found[3]["text"]
    assert marker.exists()


def test_a_failed_edit_runs_nothing_even_when_no_later_call_fits(
    server: FakeServer,
) -> None:
    turned_on(server, **{COMMANDS: {"*.py": "touch ran"}})
    Path("big.py").write_text(source(), encoding="utf-8")
    says(server, edit_of("big.py", "not there", "x"), text="Cannot")
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Cannot\n"), result.stderr
    assert not Path("ran").exists()


def test_without_the_extension_the_requests_are_as_before(server: FakeServer) -> None:
    put(
        Path.home() / ".ppi" / "settings.json",
        settings(server) | {COMMANDS: ON[COMMANDS]},
    )
    Path("big.py").write_text(source(wrong_line=150), encoding="utf-8")
    says(server, edit_of("big.py", BAD, TARGET), text="Done")
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n"), result.stderr
    (found,) = tool_results(server.requests[1])
    assert found["text"] == "Successfully replaced 1 block(s) in big.py."
    assert "ruff" not in found["text"]


def test_with_the_extension_and_no_commands_the_requests_are_as_before(
    server: FakeServer,
) -> None:
    put(
        Path.home() / ".ppi" / "settings.json",
        settings(server) | {"extensions": [NAME]},
    )
    Path("big.py").write_text(source(wrong_line=150), encoding="utf-8")
    says(server, edit_of("big.py", BAD, TARGET), text="Done")
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n"), result.stderr
    (found,) = tool_results(server.requests[1])
    assert found["text"] == "Successfully replaced 1 block(s) in big.py."
    assert "ruff" not in found["text"]


@pytest.mark.parametrize(
    "wrong",
    [
        {COMMANDS: "*.py"},
        {COMMANDS: ["*.py"]},
        {COMMANDS: {"*.py": ""}},
        {COMMANDS: {"*.py": 3}},
        {COMMANDS: {"[z-a].py": "true"}},
        {TIMEOUT: 0, COMMANDS: {"*.py": "ruff check"}},
        {TIMEOUT: "10", COMMANDS: {"*.py": "ruff check"}},
    ],
)
def test_a_wrong_setting_is_an_error_that_names_the_key(
    server: FakeServer, wrong: dict[str, Any]
) -> None:
    put(
        Path.home() / ".ppi" / "settings.json",
        settings(server) | {"extensions": [NAME]} | wrong,
    )
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (1, ""), result.stderr
    assert "in the settings" in result.stderr
    assert server.requests == []


def test_an_untrusted_project_runs_nothing(server: FakeServer) -> None:
    put(
        Path.home() / ".ppi" / "settings.json",
        settings(server) | {"extensions": [NAME]},
    )
    put(".ppi/settings.json", {COMMANDS: {"*.py": "touch ran"}})
    says(server, write_of("ok.py", GOOD), text="Done")
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n"), result.stderr
    assert not Path("ran").exists()


def test_a_command_that_cannot_be_run_is_told_to_the_user_once(
    server: FakeServer,
) -> None:
    turned_on(server, **{COMMANDS: {"*.py": "no_such_checker_xyz"}})
    says(server, write_of("a.py", GOOD), write_of("b.py", GOOD), text="Done")
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n"), result.stderr
    assert result.stderr.count("cannot be run") == 1
    for request in server.requests[1:]:
        assert all(
            "no_such_checker_xyz" not in f["text"] for f in tool_results(request)
        )


def test_the_setting_as_the_guide_gives_it(server: FakeServer) -> None:
    """The JSON example of docs/reference/built-in-extensions.md starts the extension."""
    (block,) = [
        code
        for code in examples(GUIDE, "json")
        if COMMANDS in code and json.loads(code)[COMMANDS]
    ]
    example = json.loads(block)
    assert example["extensions"] == [NAME]
    put(Path.home() / ".ppi" / "settings.json", settings(server) | example)
    says(server, write_of("ok.py", GOOD), text="Done")
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n"), result.stderr


def test_several_edits_of_one_file_each_tell_of_the_file_as_it_is_then(
    server: FakeServer,
) -> None:
    turned_on(server)
    Path("big.py").write_text(source(wrong_line=150), encoding="utf-8")
    says(
        server,
        edit_of("big.py", BAD, TARGET),
        edit_of("big.py", TARGET, BAD),
        text="Done",
    )
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n"), result.stderr
    found = tool_results(server.requests[1])
    assert len(found) == 2
    assert "status 1" not in found[0]["text"]
    assert "status 1" in found[1]["text"] and ":299:" in found[1]["text"]


def test_the_shell_of_bash_runs_the_check_and_runs_in_the_project(
    server: FakeServer,
) -> None:
    turned_on(server, **{COMMANDS: {"*.py": "pwd > where; printf '%s' \"$0\" > shell"}})
    says(server, write_of("sub/ok.py", GOOD), text="Done")
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n"), result.stderr
    assert Path("where").read_text(encoding="utf-8").strip() == os.getcwd()


def test_a_pattern_with_a_slash_fits_the_path_and_one_without_the_name(
    server: FakeServer,
) -> None:
    turned_on(
        server,
        **{
            COMMANDS: {
                "src/*.py": "echo src >> fits",
                "main.py": "echo main >> fits",
            }
        },
    )
    says(
        server,
        write_of("src/main.py", GOOD),
        write_of("lib/main.py", GOOD),
        write_of("src/deep/x.py", GOOD),
        text="Done",
    )
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n"), result.stderr
    assert Path("fits").read_text(encoding="utf-8").split() == ["src", "main", "main"]


def test_the_path_is_found_as_edit_finds_it(server: FakeServer) -> None:
    turned_on(server, **{COMMANDS: {"*.py": 'test -e "$FILE"', "**/*.md": "exit 3"}})
    says(
        server,
        *(write_of(path, GOOD) for path in ("~/a.py", "../b.py", "c.md", "d/e.md")),
        text="Done",
    )
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n"), result.stderr
    found = [f["text"] for f in tool_results(server.requests[1])]
    assert found[:2] == [
        "Successfully wrote to ~/a.py",
        "Successfully wrote to ../b.py",
    ]
    assert all("status 3" in text for text in found[2:])


def test_endless_output_is_not_called_a_timeout(server: FakeServer) -> None:
    turned_on(server, **{COMMANDS: {"*.py": "yes"}})
    says(server, write_of("a.py", GOOD), text="Done")
    assert run("-p", "Go").returncode == 0
    (found,) = tool_results(server.requests[1])
    assert "did not stop writing" in found["text"] and "seconds" not in found["text"]


def test_ctrl_c_does_not_wait_for_the_changes_that_come_after(
    server: FakeServer,
) -> None:
    turned_on(server, **{COMMANDS: {"*.py": "touch ran; sleep 60"}})
    says(server, *(write_of(f"{n}.py", GOOD) for n in range(3)), text="Done")
    with subprocess.Popen([PPI, "-p", "Go"], stdin=subprocess.DEVNULL) as process:
        wait_until(Path("ran").exists)
        before = time.monotonic()
        process.send_signal(signal.SIGINT)
        assert process.wait(10) == -signal.SIGINT
        assert time.monotonic() - before < 1.5
    assert not Path("1.py").exists()
    texts = [
        entry["message"]["content"][0]["text"]
        for entry in map(json.loads, saved().read_text().splitlines())
        if entry.get("message", {}).get("role") == "toolResult"
    ]
    assert texts == ["Successfully wrote to 0.py", *["Operation aborted"] * 2]
