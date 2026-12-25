"""The tools that change files: write and edit."""

import asyncio
import json
import os
import random
import resource
import signal
import subprocess
import sys
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path

import pytest
from fake_server import FakeServer, anthropic_reply, anthropic_tools
from test_tools import call, project, text

from ppi import (
    AgentEvent,
    ExtensionAPI,
    ExtensionContext,
    ToolResultEvent,
    create_agent_session,
)

__all__ = ["project"]


async def test_model_creates_and_overwrites_a_file(
    server: FakeServer, project: Path
) -> None:
    made, replaced = await call(
        server,
        ("write", {"path": "src/new/notes.txt", "content": "Buy müsli\r\n"}),
        ("write", {"path": "src/new/../new/notes.txt", "content": "Done"}),
    )
    assert (text(made), made["isError"]) == (
        "Successfully wrote to src/new/notes.txt",
        False,
    )
    assert text(replaced) == "Successfully wrote to src/new/../new/notes.txt"
    assert (project / "src/new/notes.txt").read_bytes() == b"Done"
    (made,) = await call(server, ("write", {"path": "a", "content": "Buy müsli\r\n"}))
    assert (project / "a").read_bytes() == "Buy müsli\r\n".encode()
    assert set(os.listdir(project)) == {"src", "a"}


async def test_replaced_file_keeps_its_permissions_and_links(
    server: FakeServer, project: Path
) -> None:
    script = project / "run.sh"
    script.write_text("old", encoding="utf-8")
    script.chmod(0o750)
    os.utime(script, (0, 0))
    (project / "link").symlink_to("run.sh")
    (project / "dangling").symlink_to("made")
    old_umask = os.umask(0o027)
    try:
        results = await call(
            server,
            ("write", {"path": "link", "content": ""}),
            ("write", {"path": "dangling", "content": "new"}),
        )
    finally:
        os.umask(old_umask)
    assert not any(result["isError"] for result in results)
    assert (project / "link").readlink() == Path("run.sh")
    assert (project / "dangling").readlink() == Path("made")
    assert script.read_bytes() == b""
    assert script.stat().st_mode & 0o777 == 0o750
    assert script.stat().st_mtime > 0
    assert (project / "made").stat().st_mode & 0o777 == 0o640


@pytest.mark.skipif(sys.platform != "darwin", reason="uses the tools of macOS")
async def test_access_list_and_attributes_survive_on_macos(
    server: FakeServer, project: Path
) -> None:
    notes = project / "notes.txt"
    notes.write_text("old", encoding="utf-8")
    setup = (
        "chmod +a 'everyone deny execute' notes.txt; xattr -w user.tag red notes.txt"
    )
    await call(server, ("bash", {"command": setup}))
    await call(server, ("write", {"path": "notes.txt", "content": "new"}))
    assert notes.read_bytes() == b"new"
    (listed,) = await call(server, ("bash", {"command": "ls -le@ notes.txt"}))
    assert "everyone deny execute" in text(listed)
    assert "user.tag" in text(listed)


async def test_changes_happen_in_place(server: FakeServer, project: Path) -> None:
    locked = project / "locked"
    locked.mkdir()
    (locked / "one").write_bytes(b"old")
    (locked / "one").chmod(0o600)
    (locked / "two").hardlink_to(locked / "one")
    before = (locked / "one").stat()
    if sys.platform == "darwin":
        # What a directory hands to its new files must not reach an old one.
        entry = "everyone allow read,file_inherit"
        await call(server, ("bash", {"command": f"chmod +a '{entry}' locked"}))
    locked.chmod(0o500)
    edits = [{"oldText": "longer", "newText": "new"}]
    results = await call(
        server,
        ("write", {"path": "locked/one", "content": "longer than before"}),
        ("edit", {"path": "locked/two", "edits": edits}),
        ("bash", {"command": "ls -l locked/one"}),
    )
    assert not any(result["isError"] for result in results)
    assert (locked / "one").read_bytes() == b"new than before"
    after = (locked / "two").stat()
    assert (after.st_ino, after.st_mode) == (before.st_ino, before.st_mode)
    # A plus after the mode would show an access list.
    assert text(results[2]).startswith("-rw-------")
    assert not text(results[2]).startswith("-rw-------+")


@pytest.fixture
def small_files_only(project: Path) -> Iterator[None]:
    """Make the system refuse the rest of a file after 100 kB, like a full disk."""
    (project / "large").write_bytes(b"o" * 150_000)
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (100_000, limits[1]))
    yield
    resource.setrlimit(resource.RLIMIT_FSIZE, limits)


@pytest.mark.usefixtures("small_files_only")
async def test_failed_write_is_undone_and_explained(
    server: FakeServer, project: Path
) -> None:
    (project / "notes.txt").write_bytes(b"Buy milk")
    long = "x" * 200_000
    results = await call(
        server,
        ("write", {"path": "notes.txt", "content": long}),
        ("write", {"path": "new.txt", "content": long}),
        # Too large to be put back either.
        ("write", {"path": "large", "content": long}),
    )
    assert all(result["isError"] for result in results)
    kept, new, lost = map(text, results)
    failed = "Could not write {}: File too large. "
    assert kept == failed.format(project / "notes.txt") + "The file is unchanged."
    assert new == failed.format(project / "new.txt") + "The file was not created."
    assert lost.startswith(
        failed.format(project / "large")
        + "Putting the old content back failed too: File too large. The file may be damaged"
    )
    assert (project / "notes.txt").read_bytes() == b"Buy milk"
    assert not (project / "new.txt").exists()


async def test_change_that_has_begun_is_over_when_the_prompt_ends(
    server: FakeServer, project: Path
) -> None:
    # So much that the change is still being written when its first byte is there.
    rest = b"x" * 30_000_000
    (project / "big").write_bytes(b"old" + rest)
    (project / "small").write_bytes(b"old")
    edits = [{"oldText": "old", "newText": "N"}]
    server.reply(
        *anthropic_tools(
            ("edit", {"path": "big", "edits": edits}),
            ("edit", {"path": "small", "edits": edits}),
        )
    )
    with (project / "big").open("rb", buffering=0) as big:
        async with await create_agent_session(persist=False) as session:
            prompt = asyncio.create_task(session.prompt("Go"))
            # A file cannot tell us that it changes.
            while os.pread(big.fileno(), 1, 0) == b"o":  # noqa: ASYNC110
                await asyncio.sleep(0)
            prompt.cancel()
            with pytest.raises(asyncio.CancelledError):
                await prompt
            size = os.stat(project / "big").st_size
    assert size == len(b"N" + rest)
    assert (project / "big").read_bytes() == b"N" + rest
    assert (project / "small").read_bytes() in (b"old", b"N")


async def test_what_cannot_be_changed_is_refused(
    server: FakeServer, project: Path
) -> None:
    os.mkfifo(project / "fifo")
    (project / "loop").symlink_to("loop")
    (project / "file").write_bytes(b"old")
    (project / "read-only").write_bytes(b"old")
    (project / "read-only").chmod(0o444)
    expected = {
        "fifo": "is not a regular file",
        ".": "is not a regular file",
        "loop": "loop",
        "file/below": "Not a directory",
        "read-only": "Permission denied",
        "gone/../read-only": "Permission denied",
    }
    before = sorted(os.listdir(project))
    calls: list[tuple[str, dict[str, object] | str]] = [
        ("write", {"path": path, "content": "new"}) for path in expected
    ]
    results = await call(server, *calls)
    for result, message in zip(results, expected.values(), strict=True):
        assert result["isError"]
        assert message in text(result)
    assert sorted(os.listdir(project)) == before
    for path in ("file", "read-only"):
        assert (project / path).read_bytes() == b"old"


async def test_only_the_users_own_home_is_expanded(
    server: FakeServer, project: Path, tmp_path: Path
) -> None:
    edits = [{"oldText": "a", "newText": "b"}]
    results = await call(
        server,
        ("write", {"path": "~backup.txt", "content": "a"}),
        ("edit", {"path": "~backup.txt", "edits": edits}),
        ("write", {"path": "~/notes.txt", "content": "home"}),
    )
    results += await call(
        server, ("read", {"path": "~backup.txt"}), ("read", {"path": "~/notes.txt"})
    )
    assert [text(result) for result in results[3:]] == ["b", "home"]
    assert (project / "~backup.txt").read_bytes() == b"b"
    assert (tmp_path / "home" / "notes.txt").read_bytes() == b"home"


FORK = """
import asyncio, os
from ppi import AgentEvent, ExtensionAPI, ExtensionContext, ToolResultEvent, create_agent_session

async def main():
    async with await create_agent_session(persist=False) as session:
        await session.prompt("Go")

asyncio.run(main())
if child := os.fork():
    raise SystemExit(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))
asyncio.run(main())
"""


def test_forked_process_can_change_files_too(server: FakeServer, project: Path) -> None:
    for name in ("parent", "child"):
        server.reply(*anthropic_tools(("write", {"path": name, "content": "new"})))
        server.reply(*anthropic_reply("Done"))
    command = [sys.executable, "-W", "ignore", "-c", FORK]
    # In its own group, so that a child that hangs can be ended as well.
    with subprocess.Popen(command, start_new_session=True) as process:
        try:
            assert process.wait(10) == 0
        finally:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
    assert (project / "child").read_bytes() == b"new"


async def test_model_edits_a_file(server: FakeServer, project: Path) -> None:
    script = project / "run.sh"
    script.write_bytes("\ufeffa\r\nmüsli\r\nc\r\n".encode())
    script.chmod(0o750)
    (project / "link").symlink_to("run.sh")
    edits = [
        {"oldText": "a\nm", "newText": "A\nB\nm"},
        {"oldText": "c", "newText": "C"},
    ]
    (result,) = await call(server, ("edit", {"path": "link", "edits": edits}))
    assert (text(result), result["isError"]) == (
        "Successfully replaced 2 block(s) in link.",
        False,
    )
    assert script.read_bytes() == "\ufeffA\r\nB\r\nmüsli\r\nC\r\n".encode()
    assert script.stat().st_mode & 0o777 == 0o750
    assert (project / "link").is_symlink()


async def test_failed_edits_say_why_and_change_nothing(
    server: FakeServer, project: Path
) -> None:
    files = {
        "notes.txt": b"tea\nmilk\ntea\n",
        "latin": "milk f\u00fcr\n".encode("latin-1"),
        "read-only": b"milk\n",
    }
    for name, content in files.items():
        (project / name).write_bytes(content)
    (project / "read-only").chmod(0o444)
    milk = {"oldText": "milk", "newText": "beer"}
    cases: list[tuple[str, object, str]] = [
        (
            "notes.txt",
            [{"oldText": "tea", "newText": "x"}],
            "Found at least 2 occurrences",
        ),
        ("notes.txt", [{"oldText": "rum", "newText": "x"}], "Could not find the exact"),
        # One bad edit stops the good one too.
        ("notes.txt", [milk, {"oldText": "rum", "newText": ""}], "find edits[1]"),
        ("notes.txt", [{"oldText": "milk", "newText": "\ud800"}], "surrogates"),
        ("notes.txt", [], "edits must contain at least one replacement"),
        ("notes.txt", None, "'edits' is a required property"),
        ("notes.txt", "milk", "edits: 'milk' is not of type 'array'"),
        ("notes.txt", [milk, "milk"], "edits.1: 'milk' is not of type 'object'"),
        (
            "notes.txt",
            [{"oldText": "milk"}],
            "edits.0: 'newText' is a required property",
        ),
        ("latin", [milk], "latin is not valid UTF-8"),
        ("gone.txt", [milk], "Could not edit file: gone.txt. Error code: ENOENT."),
        ("read-only", [milk], "Could not edit file: read-only. Error code: EACCES."),
        (".", [milk], "is not a regular file"),
    ]
    calls: list[tuple[str, dict[str, object] | str]] = [
        ("edit", {"path": path, "edits": edits}) for path, edits, _ in cases
    ]
    results = await call(server, *calls)
    for result, (_, _, message) in zip(results, cases, strict=True):
        assert message in text(result)
        assert result["isError"]
    assert {name: (project / name).read_bytes() for name in os.listdir(project)} == (
        files
    )


async def test_edits_may_be_sent_as_text_or_as_a_single_edit(
    server: FakeServer, project: Path
) -> None:
    (project / "a").write_bytes(b"a b c")
    results = await call(
        server,
        ("edit", {"path": "a", "edits": '[{"oldText": "a", "newText": "A"}]'}),
        ("edit", {"path": "a", "edits": '{"oldText": "b", "newText": "B"}'}),
        ("edit", {"path": "a", "edits": {"oldText": "c", "newText": "C"}}),
    )
    assert not any(result["isError"] for result in results)
    assert (project / "a").read_bytes() == b"A B C"


async def test_concurrent_changes_to_one_file_are_all_applied_in_order(
    server: FakeServer, project: Path
) -> None:
    (project / "folder").mkdir()
    (project / "other").symlink_to("folder")
    (project / "link").symlink_to("folder/a.txt")
    paths = ["folder/a.txt", "other/a.txt", "link", str(project / "folder/../link")]
    if (project / "FOLDER").exists():
        paths.append("folder/A.TXT")
    # Every edit needs the text that the change before it wrote.
    calls: list[tuple[str, dict[str, object] | str]] = [
        ("write", {"path": "folder/a.txt", "content": "<0>"})
    ]
    for number in range(40):
        step = {"oldText": f"<{number}>", "newText": f"{number} <{number + 1}>"}
        path = paths[number % len(paths)]
        calls.append(("edit", {"path": path, "edits": [step]}))
    results = await call(server, *calls)
    assert [text(result) for result in results if result["isError"]] == []
    numbers = " ".join(map(str, range(40)))
    assert (project / "folder/a.txt").read_text(encoding="utf-8") == f"{numbers} <40>"
    assert os.listdir(project / "folder") == ["a.txt"]


async def test_model_is_told_how_to_change_files(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))
    async with await create_agent_session(persist=False) as session:
        await session.prompt("Hi")
    prompt = json.dumps(server.requests[0].body["system"])
    assert "- edit: Make precise file edits" in prompt
    assert "- write: Create or overwrite files" in prompt
    assert "- Use edit for targeted changes." in prompt
    assert "- Use write only for new files or complete rewrites." in prompt


# What pi 1.11.0 gives for the same file and edits.
DIFF = """\
  1 line 1
  2 line 2
- 3 line 3
  4 line 4
  5 line 5
  6 line 6
  7 line 7
  8 line 8
- 9 line 9
+ 8 nine
+ 9 ten
 10 line 10
 11 line 11
 12 line 12
 13 line 13
    ...
 27 line 27
 28 line 28
 29 line 29
 30 line 30
-31 “end”
+31 end"""
PATCH = """\
--- f.txt
+++ f.txt
@@ -1,13 +1,13 @@
 line 1
 line 2
-line 3
 line 4
 line 5
 line 6
 line 7
 line 8
-line 9
+nine
+ten
 line 10
 line 11
 line 12
 line 13
@@ -27,5 +27,5 @@
 line 27
 line 28
 line 29
 line 30
-“end”
\\ No newline at end of file
+end
"""


async def test_result_of_an_edit_shows_what_changed_but_not_to_the_model(
    server: FakeServer, project: Path
) -> None:
    lines = "".join(f"line {number}\r\n" for number in range(1, 31))
    (project / "f.txt").write_bytes(f"\ufeff{lines}“end”".encode())
    edits = [
        {"oldText": "line 3\n", "newText": ""},
        {"oldText": "line 9", "newText": "nine\nten"},
        {"oldText": '"end"', "newText": "end\n"},
    ]
    calls: list[tuple[str, dict[str, object] | str]] = [
        ("edit", {"path": "f.txt", "edits": edits}),
        ("edit", {"path": "f.txt", "edits": edits}),
        ("write", {"path": "f.txt", "content": "new"}),
    ]
    server.reply(*anthropic_tools(*calls))
    server.reply(*anthropic_reply("Done"))
    events: list[object] = []
    handled: list[object] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("tool_result")
        def remember(event: ToolResultEvent, ctx: ExtensionContext) -> None:
            handled.append(event.get("details"))

    def listener(event: AgentEvent) -> None:
        if event["type"] == "tool_execution_end":
            events.append(event["result"].get("details"))

    async with await create_agent_session(extensions=[extension]) as session:
        session.subscribe(listener)
        await session.prompt("Go")
    assert session.session_file
    entries = map(json.loads, session.session_file.read_text("utf-8").splitlines())
    messages = [entry["message"] for entry in entries if entry["type"] == "message"]
    results = [message for message in messages if message["role"] == "toolResult"]
    # The second edit fails, and pi has no details for a write either.
    details = {"diff": DIFF, "patch": PATCH, "firstChangedLine": 3}
    assert [result.get("details") for result in results] == [details, None, None]
    assert [result["isError"] for result in results] == [False, True, False]
    assert events == handled == [details, None, None]
    sent = json.dumps(server.requests[1].body)
    assert "Successfully replaced 3 block(s)" in sent
    assert "firstChangedLine" not in sent
    assert "@@" not in sent


@pytest.mark.timeout(10)
async def test_very_large_edits_are_described_quickly(
    server: FakeServer, project: Path
) -> None:
    old = [f"old {number}" for number in range(20_000)]
    new = [f"new {number}" for number in range(20_000)]
    (project / "f.txt").write_text("\n".join(["top", *old, "end"]), encoding="utf-8")
    edits = [
        {"oldText": "\n".join(old), "newText": "\n".join(new)},
        {"oldText": "top\n", "newText": "TOP "},
    ]
    (result,) = await call(server, ("edit", {"path": "f.txt", "edits": edits}))
    details = result.get("details")
    assert isinstance(details, dict)
    assert details["firstChangedLine"] == 1
    # Without a search for the shortest way, both edits together are one change.
    lines = details["patch"].splitlines()
    assert lines[2:5] == ["@@ -1,20002 +1,20001 @@", "-top", "-old 0"]
    assert lines[20_002:20_006] == ["-old 19998", "-old 19999", "+TOP new 0", "+new 1"]
    assert lines[-3:] == ["+new 19999", " end", "\\ No newline at end of file"]


@pytest.mark.parametrize(
    ("old", "edits", "diff", "hunks", "first"),
    [
        (  # Difflib alone would pair up nothing among so many equal lines.
            "id\n" + "0,0\n" * 1000 + "end\n",
            [("id", "ID"), ("end", "END")],
            "-   1 id\n+   1 ID\n"
            + "".join(f"    {n} 0,0\n" for n in range(2, 6))
            + "      ...\n"
            + "".join(f" {n:4} 0,0\n" for n in range(998, 1002))
            + "-1002 end\n+1002 END",
            ["@@ -1,5 +1,5 @@", "@@ -998,5 +998,5 @@"],
            1,
        ),
        ("a\nb\n", [("a\nb\n", "")], "-1 a\n-2 b", ["@@ -1,2 +0,0 @@"], 1),
        (  # Neighbours are one change, and what follows is left out.
            "a\nb\n1\n2\n3\n4\n5\n",
            [("a", "x\ny"), ("b", "z\f\u2028")],
            "-1 a\n-2 b\n+1 x\n+2 y\n+3 z\f\u2028\n 3 1\n 4 2\n 5 3\n 6 4\n   ...",
            ["@@ -1,6 +1,7 @@"],
            1,
        ),
        (
            "".join(f"{n}\n" for n in range(1, 10)),
            [("1\n", ""), ("9\n", "x\ny\nz\n")],
            "- 1 1\n"
            + "".join(f"  {n} {n}\n" for n in range(2, 9))
            + "- 9 9\n+ 8 x\n+ 9 y\n+10 z",
            ["@@ -1,9 +1,10 @@"],
            1,
        ),
        (
            "".join(f"{n}\n" for n in range(1, 13)),
            [("1\n2\n", "1\nnew\n2\n"), ("12", "x")],
            "  1 1\n+ 2 new\n"
            + "".join(f"  {n} {n}\n" for n in range(2, 6))
            + "    ...\n"
            + "".join(f" {n:2} {n}\n" for n in range(8, 12))
            + "-12 12\n+13 x",
            ["@@ -1,5 +1,6 @@", "@@ -8,5 +9,5 @@"],
            2,
        ),
    ],
)
async def test_what_the_result_of_an_edit_shows(
    server: FakeServer,
    project: Path,
    old: str,
    edits: list[tuple[str, str]],
    diff: str,
    hunks: list[str],
    first: int,
) -> None:
    (project / "f.txt").write_text(old, encoding="utf-8")
    asked = [{"oldText": before, "newText": after} for before, after in edits]
    (result,) = await call(server, ("edit", {"path": "f.txt", "edits": asked}))
    details = result.get("details")
    assert isinstance(details, dict)
    assert details["diff"] == diff
    assert [x for x in details["patch"].split("\n") if x.startswith("@@")] == hunks
    assert details["firstChangedLine"] == first


async def test_edit_aborted_before_it_writes_claims_nothing(
    server: FakeServer, project: Path
) -> None:
    # So many equal lines take a while to compare.
    kinds = random.Random(1)
    lines = "".join(f"line {kinds.randrange(150)}\n" for _ in range(30_000))
    old = f"first\n{lines}last\n"
    (project / "f.txt").write_text(old, encoding="utf-8")
    edits = [{"oldText": old, "newText": f"new\n{lines}new\n"}]
    server.reply(*anthropic_tools(("edit", {"path": "f.txt", "edits": edits})))
    async with await create_agent_session(persist=False) as session:
        started = asyncio.Event()

        def listener(event: AgentEvent) -> None:
            if event["type"] == "tool_execution_start":
                started.set()

        session.subscribe(listener)
        prompt = asyncio.create_task(session.prompt("Go"))
        await started.wait()
        # Most likely while the change is being described, but any moment will do.
        await asyncio.sleep(0.1)
        await session.abort()
        await prompt
        (result,) = [m for m in session.messages if m["role"] == "toolResult"]
    assert (text(result), result["isError"]) == ("Operation aborted", True)
    assert "details" not in result
    assert (project / "f.txt").read_text(encoding="utf-8") == old
