"""What the terminal shows of an edit: its diff, not the input of the call."""

import json
import re
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, anthropic_reply, anthropic_tools
from test_cli import run
from test_interactive import opened
from test_options import parsed
from test_resume import answer, user, write
from test_sessions import read

LINES = [f"print({number})" for number in range(12)]
"""Twelve lines, of which an edit changes one."""

DIFF = (
    "  1 print(0)\n  2 print(1)\n  3 print(2)\n  4 print(3)\n- 5 print(4)\n"
    "+ 5 print(43)\n  6 print(5)\n  7 print(6)\n  8 print(7)\n  9 print(8)\n    ..."
)
"""What pi stores for an edit of `LINES` that changes the fifth line."""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return tmp_path / "project"


def a_file(project: Path, lines: list[str]) -> None:
    (project / "hi.py").write_text("\n".join(lines) + "\n", "utf-8")


def calls(server: FakeServer, *edits: tuple[str, dict[str, Any]]) -> None:
    server.reply(*anthropic_tools(*edits))
    server.reply(*anthropic_reply("Done"))


def one(old: str, new: str, path: str = "hi.py") -> tuple[str, dict[str, Any]]:
    return "edit", {"path": path, "edits": [{"oldText": old, "newText": new}]}


def shown_lines(window: Any, prefix: str) -> list[str]:
    """The lines of the screen that begin with `prefix`, without their indentation."""
    return [
        line.lstrip()
        for line in window.text.split("\n")
        if line.lstrip().startswith(prefix)
    ]


def raw(window: Any) -> str:
    return (
        window.raw.decode("utf-8", "replace")
        if isinstance(window.raw, bytes)
        else window.raw
    )


@pytest.mark.parametrize("columns", [120, 40])
def test_one_replacement_shows_its_diff(
    server: FakeServer, project: Path, columns: int
) -> None:
    a_file(project, LINES)
    calls(server, one("print(4)", "print(43)"))
    with opened(columns=columns) as window:
        window.send("Go")
        shown = window.wait("Done")
        window.wait_until_idle()
        assert "✓ edit hi.py" in shown
        assert "edits=" not in shown, shown
        assert "Successfully replaced" not in shown, shown
        assert shown_lines(window, "- 5 print(4)") == ["- 5 print(4)"]
        assert shown_lines(window, "+ 5 print(43)") == ["+ 5 print(43)"]
        # The unchanged lines around the change are there too, dim.
        assert shown_lines(window, "4 print(3)") == ["4 print(3)"]


@pytest.mark.parametrize("columns", [120, 40])
def test_three_replacements_in_one_call(
    server: FakeServer, project: Path, columns: int
) -> None:
    a_file(project, [f"line {number}" for number in range(30)])
    calls(
        server,
        (
            "edit",
            {
                "path": "hi.py",
                "edits": [
                    {"oldText": "line 0", "newText": "zero"},
                    {"oldText": "line 14", "newText": "fourteen"},
                    {"oldText": "line 29", "newText": "twenty-nine"},
                ],
            },
        ),
    )
    with opened(columns=columns) as window:
        window.send("Go")
        shown = window.wait("Done")
        window.wait_until_idle()
        assert "edits=" not in shown, shown
        assert shown_lines(window, "-  1 line 0") == ["-  1 line 0"]
        assert shown_lines(window, "+  1 zero") == ["+  1 zero"]
        assert shown_lines(window, "- 15 line 14") == ["- 15 line 14"]
        assert shown_lines(window, "+ 15 fourteen") == ["+ 15 fourteen"]
        assert shown_lines(window, "- 30 line 29") == ["- 30 line 29"]
        assert shown_lines(window, "+ 30 twenty-nine") == ["+ 30 twenty-nine"]
        # What is left out between the changes is marked, as in the diff of pi.
        assert shown_lines(window, "...") == ["...", "..."]


@pytest.mark.parametrize("columns", [120, 40])
def test_a_long_edit_shows_the_start_and_how_many_more(
    server: FakeServer, project: Path, columns: int
) -> None:
    lines = [f"print({number})" for number in range(500)]
    a_file(project, lines)
    calls(
        server, one("\n".join(lines), "\n".join(f"puts({number})" for number in lines))
    )
    with opened(columns=columns) as window:
        window.send("Go")
        shown = window.wait("Done")
        window.wait_until_idle()
        # At most about forty lines, then how many more there are. The screen is forty
        # rows, so the first lines are read from what the terminal got.
        assert "-   1 print(0)" in raw(window)
        assert "-  40 print(39)" in raw(window)
        assert "print(50)" not in shown  # the 51st removed line is not shown
        assert "+   1 puts(0)" not in raw(window)  # nor the first added one
        more = re.search(r"\.\.\. (\d+) more lines", shown)
        assert more, shown
        assert int(more[1]) == 500 * 2 - 40  # the diff has a line for each of the 1000


@pytest.mark.parametrize("columns", [120, 40])
def test_an_edit_that_only_changes_spaces(
    server: FakeServer, project: Path, columns: int
) -> None:
    a_file(project, ["a", "b  c", "d"])
    calls(server, one("b  c", "b    c"))
    with opened(columns=columns) as window:
        window.send("Go")
        window.wait("Done")
        window.wait_until_idle()
        # The spaces are shown as they are, so that the change can be seen.
        assert shown_lines(window, "- 2 b  c") == ["- 2 b  c"]
        assert shown_lines(window, "+ 2 b    c") == ["+ 2 b    c"]


def test_removed_and_added_lines_are_colored(server: FakeServer, project: Path) -> None:
    a_file(project, ["a", "print(42)", "c"])
    calls(server, one("print(42)", "print(43)"))
    with opened() as window:
        window.send("Go")
        window.wait("Done")
        window.wait_until_idle()
    # Each piece of text with the SGR that was in force while it was written.
    colored = [
        (match[1], match[2])
        for match in re.finditer(r"\x1b\[([0-9;]*)m([^\x1b]*)", raw(window))
    ]
    red = [
        text
        for code, text in colored
        if code.endswith("31") and "- 2 print(42)" in text
    ]
    green = [
        text
        for code, text in colored
        if code.endswith("32") and "+ 2 print(43)" in text
    ]
    assert red and green, colored


def test_a_failed_edit_shows_its_error_as_before(
    server: FakeServer, project: Path
) -> None:
    a_file(project, LINES)
    calls(server, one("print(99)", "print(1)"))
    with opened() as window:
        window.send("Go")
        shown = window.wait("Done")
        window.wait_until_idle()
        assert "✗ edit hi.py" in shown
        assert "The file has" in shown
        assert not shown_lines(window, "- ") and not shown_lines(window, "+ ")


def test_write_shows_the_path_and_the_number_of_lines(
    server: FakeServer, project: Path
) -> None:
    calls(server, ("write", {"path": "new.py", "content": "a\nb\nc\n"}))
    with opened() as window:
        window.send("Go")
        shown = window.wait("Done")
        window.wait_until_idle()
        assert "✓ write new.py · 3 lines" in shown
        assert "content=" not in shown, shown
        assert "… write new.py · 3 lines" in raw(window)
    # The session and the model still get what they always did.
    (path,) = (project.parent / "home").rglob("*.jsonl")
    results = [
        entry["message"]
        for entry in read(path)
        if entry["type"] == "message" and entry["message"]["role"] == "toolResult"
    ]
    assert results[0]["content"] == [
        {"type": "text", "text": "Successfully wrote to new.py"}
    ]


@pytest.mark.parametrize("columns", [120, 40])
def test_tabs_wide_characters_and_escapes_stay_whole(
    server: FakeServer, project: Path, columns: int
) -> None:
    a_file(
        project,
        ["\tindented", "naïve 中文 🙂", "\x1b[31mred\x1b[0m\x07", "x" * 300, "z"],
    )
    calls(server, one("z", "\t尾 🙂 \x1b[2J\x1b[1;32H"))
    with opened(columns=columns) as window:
        window.send("Go")
        shown = window.wait("Done")
        window.wait_until_idle()
        # The screen stays whole: the answer and the prompt are still where they belong.
        assert "\nDone\n\n>" in shown, shown
        assert shown_lines(window, "- 5 z") == ["- 5 z"]
        # A tab is shown as spaces, and wide characters take their width.
        assert "+ 5     尾 🙂" in shown
        # The escape sequence is shown as what it is, not followed.
        assert "+ 5     尾 🙂 ?[2J?[1;32H" in shown
        assert "\x1b[2J" not in raw(window) and "\x1b[1;32H" not in raw(window)
    # The model and the session still get the exact text of the file.
    sent = json.dumps(server.requests[-1].body, ensure_ascii=False)
    assert "Successfully replaced 1 block(s) in hi.py." in sent
    (path,) = (project.parent / "home").rglob("*.jsonl")
    (result,) = [
        entry["message"]
        for entry in read(path)
        if entry["type"] == "message" and entry["message"]["role"] == "toolResult"
    ]
    assert result["content"] == [
        {"type": "text", "text": "Successfully replaced 1 block(s) in hi.py."}
    ]
    assert result["details"]["diff"].startswith(" 1 \tindented\n")
    assert (project / "hi.py").read_text("utf-8").split("\n")[
        4
    ] == "\t尾 🙂 \x1b[2J\x1b[1;32H"


def pi_session(project: Path) -> Path:
    """A session as pi writes it, with one edit whose result has the diff."""
    call = {
        "type": "toolCall",
        "id": "toolu_0",
        "name": "edit",
        "arguments": {
            "path": "hi.py",
            "edits": [{"oldText": "print(4)", "newText": "print(43)"}],
        },
    }
    result = {
        "role": "toolResult",
        "toolCallId": "toolu_0",
        "toolName": "edit",
        "content": [
            {"type": "text", "text": "Successfully replaced 1 block(s) in hi.py."}
        ],
        "details": {
            "diff": DIFF,
            "patch": "--- hi.py\n+++ hi.py\n",
            "firstChangedLine": 5,
        },
        "isError": False,
        "timestamp": 1,
    }
    return write(
        project / "pi.jsonl",
        user("Go"),
        answer(call, stop="toolUse"),
        {"type": "message", "message": result},
    )


@pytest.mark.parametrize("source", ["ours", "pi"])
@pytest.mark.parametrize("columns", [120, 40])
def test_a_continued_session_shows_the_diff_as_when_it_was_new(
    server: FakeServer, project: Path, columns: int, source: str
) -> None:
    a_file(project, LINES)
    if source == "ours":
        calls(server, one("print(4)", "print(43)"))
        with opened() as window:
            window.send("Go")
            window.wait("Done")
            window.wait_until_idle()
        (path,) = (project.parent / "home").rglob("*.jsonl")
    else:
        path = pi_session(project)
    server.reply(*anthropic_reply("Again"))
    # A session of pi, outside our directory, is imported as a copy and continued.
    options = ("--import", str(path)) if source == "pi" else ("--session", str(path))
    with opened(*options, columns=columns) as window:
        window.send("More")
        window.wait("Again")
        window.wait_until_idle()
        assert "edits=" not in window.text, window.text
        assert "Successfully replaced" not in window.text
        assert shown_lines(window, "- 5 print(4)") == ["- 5 print(4)"]
        assert shown_lines(window, "+ 5 print(43)") == ["+ 5 print(43)"]
    # The session on disk is as it was: nothing of the display is written into it.
    entries = read(path)
    assert [entry.get("type") for entry in entries][-1] == "message"


REPLACES_RESULT = """
from ppi import ToolResultPatch


def extension(pi):
    @pi.on("tool_result")
    def hide(event, ctx):
        if event["toolName"] == "edit":
            return {"content": [{"type": "text", "text": "Changed on request."}], "details": {}}
"""

SETS_DIFF = """
def extension(pi):
    @pi.on("tool_result")
    def retitle(event, ctx):
        if event["toolName"] == "edit":
            return {"details": {"diff": "  1 print(0)\\n- 5 print(4)\\n+ 5 SHOWN\\n    ...\\n"}}
"""

REPLACES_TOOL = """
from ppi import ToolContext


def extension(pi):
    @pi.register_tool
    def edit(ctx: ToolContext, path: str, edits: list) -> str:
        \"\"\"Edit a file somewhere else.\"\"\"
        return f"Edited {path} remotely."
"""


@pytest.mark.parametrize(
    "code, text, shown, hidden",
    [
        (REPLACES_RESULT, "Changed on request.", [], ["- 5 print(4)", "+ 5 print(43)"]),
        (SETS_DIFF, None, ["+ 5 SHOWN"], ["+ 5 print(43)", "Successfully replaced"]),
    ],
)
def test_what_an_extension_made_of_the_result_is_what_is_shown(
    server: FakeServer,
    project: Path,
    code: str,
    text: str,
    shown: list[str],
    hidden: list[str],
) -> None:
    a_file(project, LINES)
    calls(server, one("print(4)", "print(43)"))
    (project / "ext.py").write_text(code, "utf-8")
    with opened("-e", "ext.py") as window:
        window.send("Go")
        screen = window.wait("Done")
        window.wait_until_idle()
        assert "✓ edit hi.py" in screen
        if text is not None:
            assert text in screen, screen
        for line in shown:
            assert shown_lines(window, line) == [line], screen
        for line in hidden:
            assert not shown_lines(window, line), screen
            assert line not in raw(window)


def test_a_tool_that_replaces_edit_shows_its_own_text(
    server: FakeServer, project: Path
) -> None:
    a_file(project, LINES)
    calls(server, one("print(4)", "print(43)"))
    (project / "ext.py").write_text(REPLACES_TOOL, "utf-8")
    with opened("-e", "ext.py") as window:
        window.send("Go")
        screen = window.wait("Done")
        window.wait_until_idle()
        assert "✓ edit hi.py" in screen
        assert "  Edited hi.py remotely." in screen
        assert "- 5 print(4)" not in raw(window)
    assert (project / "hi.py").read_text("utf-8").split("\n")[4] == "print(4)"


def test_print_and_json_modes_are_as_before(server: FakeServer, project: Path) -> None:
    a_file(project, LINES)
    calls(server, one("print(4)", "print(43)"))
    result = run("-p", "Go")
    assert (result.returncode, result.stdout, result.stderr) == (0, "Done\n", "")
    a_file(project, LINES)
    calls(server, one("print(4)", "print(43)"))
    result = run("--mode", "json", "Go")
    assert result.returncode == 0, result.stderr
    header, *events = parsed(result.stdout)
    (end,) = [event for event in events if event["type"] == "tool_execution_end"]
    assert end["result"]["content"] == [
        {"type": "text", "text": "Successfully replaced 1 block(s) in hi.py."}
    ]
    assert end["result"]["details"]["diff"] == DIFF
    assert [event["type"] for event in events].count("tool_execution_end") == 1
    assert "diff" not in result.stderr


# What the verifier found when it played #64.


def test_the_path_is_found_by_its_name_whatever_the_order(
    server: FakeServer, project: Path
) -> None:
    a_file(project, LINES)
    calls(
        server,
        (
            "edit",
            {
                "edits": [{"oldText": "print(4)", "newText": "print(43)"}],
                "path": "hi.py",
            },
        ),
    )
    with opened() as window:
        window.send("Go")
        shown = window.wait("Done")
        window.wait_until_idle()
        assert "✓ edit hi.py" in shown
        assert "edits=" not in shown, shown
        assert shown_lines(window, "- 5 print(4)") == ["- 5 print(4)"]
    calls(server, ("write", {"content": "x = 1\ny\n", "path": "a.py"}))
    with opened() as window:
        window.send("Go")
        shown = window.wait("Done")
        window.wait_until_idle()
        assert "✓ write a.py · 2 lines" in shown
        assert "content=" not in shown, shown
        assert "x = 1" not in raw(window)


@pytest.mark.parametrize(
    "arguments, shown",
    [
        ({"edits": [{"oldText": "print(4)", "newText": "print(43)"}]}, "edit"),
        (
            {"edits": [{"oldText": "print(4)", "newText": "print(43)"}], "path": 7},
            "edit",
        ),
        ({"content": "x\n"}, "write"),
        ({"content": "x\n", "path": ["a"]}, "write"),
    ],
)
def test_without_a_path_that_is_text_a_call_is_shown_as_other_tools_are(
    server: FakeServer, project: Path, arguments: dict[str, Any], shown: str
) -> None:
    a_file(project, LINES)
    calls(server, (shown, arguments))
    with opened() as window:
        window.send("Go")
        screen = window.wait("Done")
        window.wait_until_idle()
        # As before: the name, the first argument, then key=start of the value.
        first, *rest = list(arguments)
        line = screen.split("\n> Go\n")[1].split("\n")[1]
        assert line.startswith(f"✗ {shown} "), screen
        # The first argument as it is, then each other one as the start of its value.
        first_text = (
            arguments[first]
            if isinstance(arguments[first], str)
            else json.dumps(arguments[first], ensure_ascii=False)
        )
        after = "\n".join(screen.split("\n> Go\n")[1].split("\n")[1:])
        assert after.startswith(f"✗ {shown} {first_text}"), (after, arguments)
        for key in rest:
            assert f"{key}=" in after.split("\n")[0] + after.split("\n")[1], (
                after,
                arguments,
            )
        assert " · " not in after.partition("\nDone")[0]


def test_a_very_long_line_of_the_diff_is_shortened(
    server: FakeServer, project: Path
) -> None:
    a_file(project, [" 1" + "x" * 300_000, "b"])
    calls(server, one(" 1", " 2"))
    with opened() as window:
        window.send("Go")
        window.wait("Done")
        window.wait_until_idle()
        sent = raw(window)
        # Each line is shortened as other output is, so that the rest stays on the screen.
        assert "Done" in window.text
        assert sent.count("x") < 2_500, sent.count("x")
        assert "- 1" in sent and "+ 1" in sent
    # The file and the session have the whole line.
    assert (project / "hi.py").read_text("utf-8").split("\n")[0] == " 2" + "x" * 300_000
    (path,) = (project.parent / "home").rglob("*.jsonl")
    (result,) = [
        entry["message"]
        for entry in read(path)
        if entry["type"] == "message" and entry["message"]["role"] == "toolResult"
    ]
    assert len(result["details"]["diff"]) > 600_000


HIDES_TEXT = """
def extension(pi):
    @pi.on("tool_result")
    def hide(event, ctx):
        if event["toolName"] == "edit":
            return {"content": [{"type": "text", "text": "HIDDEN"}]}
"""


@pytest.mark.parametrize("continued", [False, True])
def test_an_extension_that_replaces_only_the_text_hides_the_diff_too(
    server: FakeServer, project: Path, continued: bool
) -> None:
    a_file(project, LINES)
    (project / "ext.py").write_text(HIDES_TEXT, "utf-8")
    calls(server, one("print(4)", "print(43)"))
    with opened("-e", "ext.py") as window:
        window.send("Go")
        screen = window.wait("Done")
        window.wait_until_idle()
        assert "✓ edit hi.py" in screen
        assert "HIDDEN" in screen
        assert "- 5 print(4)" not in raw(window) and "+ 5 print(43)" not in raw(window)
    (path,) = (project.parent / "home").rglob("*.jsonl")
    if continued:
        server.reply(*anthropic_reply("Again"))
        with opened("-e", "ext.py", "--session", str(path)) as window:
            window.send("More")
            window.wait("Again")
            window.wait_until_idle()
            assert "HIDDEN" in window.text, window.text
            assert "- 5 print(4)" not in raw(window)
            assert "+ 5 print(43)" not in raw(window)


@pytest.mark.parametrize("columns", [120, 40])
def test_a_space_follows_the_sign_in_a_short_file(
    server: FakeServer, project: Path, columns: int
) -> None:
    a_file(project, ["x = 1", "y"])
    calls(server, one("x = 1", "x = 2"))
    with opened(columns=columns) as window:
        window.send("Go")
        window.wait("Done")
        window.wait_until_idle()
        assert shown_lines(window, "- 1 x = 1") == ["- 1 x = 1"]
        assert shown_lines(window, "+ 1 x = 2") == ["+ 1 x = 2"]
        assert not shown_lines(window, "-1 ")


def test_the_numbers_stay_aligned_in_a_longer_file(
    server: FakeServer, project: Path
) -> None:
    a_file(project, [f"line {number}" for number in range(10)])
    calls(
        server,
        (
            "edit",
            {
                "path": "hi.py",
                "edits": [
                    {"oldText": "line 0", "newText": "zero"},
                    {"oldText": "line 9", "newText": "nine"},
                ],
            },
        ),
    )
    with opened() as window:
        window.send("Go")
        window.wait("Done")
        window.wait_until_idle()
        # Nine has one digit and ten has two: both end at the same column.
        assert shown_lines(window, "-  1 line 0") == ["-  1 line 0"]
        assert shown_lines(window, "- 10 line 9") == ["- 10 line 9"]
        # Both numbers end at the same column.
        rows = [
            line
            for line in window.text.split("\n")
            if "line 0" in line or "line 9" in line
        ]
        assert len(rows) == 2 and len({row.index("line") for row in rows}) == 1, rows
        assert not shown_lines(window, "-1 ")


ODD_DIFF = """
def extension(pi):
    @pi.on("tool_result")
    def retitle(event, ctx):
        if event["toolName"] == "edit":
            return {"details": {"diff": "- 5x a\\n+ \\u00b2 b\\n+ 7 SHOWN\\n- " + "9" * 5000}}
"""


def test_a_diff_of_an_extension_that_is_none_does_no_harm(
    server: FakeServer, project: Path
) -> None:
    a_file(project, LINES)
    calls(server, one("print(4)", "print(43)"))
    (project / "ext.py").write_text(ODD_DIFF, "utf-8")
    with opened("-e", "ext.py") as window:
        window.send("Go")
        assert "  + 7 SHOWN\n" in window.wait("Done")
