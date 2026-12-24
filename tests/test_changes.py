"""The tools that change files: write and edit."""

import asyncio
import json
import os
import resource
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from fake_server import FakeServer, anthropic_reply, anthropic_tools
from test_tools import call, project, text

from ppi import create_agent_session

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


@pytest.fixture
def small_files_only() -> Iterator[None]:
    """Make the system refuse the rest of a file after 100 kB, like a full disk."""
    limits = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (100_000, limits[1]))
    yield
    resource.setrlimit(resource.RLIMIT_FSIZE, limits)


@pytest.mark.usefixtures("small_files_only")
async def test_failed_write_leaves_the_file_as_it_was(
    server: FakeServer, project: Path
) -> None:
    (project / "notes.txt").write_text("Buy milk", encoding="utf-8")
    (result,) = await call(
        server, ("write", {"path": "notes.txt", "content": "x" * 200_000})
    )
    assert result["isError"]
    assert "File too large" in text(result)
    assert (project / "notes.txt").read_bytes() == b"Buy milk"
    assert os.listdir(project) == ["notes.txt"]


async def test_cancelled_changes_are_whole_and_over_when_the_prompt_ends(
    server: FakeServer, project: Path
) -> None:
    new = {"big": b"x" * 5_000_000, "small": b"new"}
    for name in new:
        (project / name).write_bytes(b"old")
    server.reply(
        *anthropic_tools(
            ("write", {"path": "big", "content": new["big"].decode()}),
            ("write", {"path": "small", "content": new["small"].decode()}),
        )
    )
    async with await create_agent_session(persist=False) as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        # A file cannot tell us that it is there.
        while not any(  # noqa: ASYNC110
            name.startswith(".ppi-") for name in os.listdir(project)
        ):
            await asyncio.sleep(0)
        prompt.cancel()
        with pytest.raises(asyncio.CancelledError):
            await prompt
    assert sorted(os.listdir(project)) == ["big", "small"]
    for name, content in new.items():
        assert (project / name).read_bytes() in (b"old", content)


async def test_files_that_cannot_be_replaced_safely_are_refused(
    server: FakeServer, project: Path
) -> None:
    os.mkfifo(project / "fifo")
    (project / "loop").symlink_to("loop")
    (project / "one").write_text("old", encoding="utf-8")
    (project / "two").hardlink_to(project / "one")
    (project / "read-only").write_text("old", encoding="utf-8")
    (project / "read-only").chmod(0o444)
    (project / "locked").mkdir()
    (project / "locked" / "a").write_text("old", encoding="utf-8")
    (project / "locked").chmod(0o500)
    expected = {
        "fifo": "is not a regular file",
        ".": "is not a regular file",
        "loop": "loop",
        "one": "hard links",
        "one/below": "Not a directory",
        "read-only": "Permission denied",
        "gone/../read-only": "Permission denied",
        "locked/a": "its directory",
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
    for path in ("one", "two", "read-only", "locked/a"):
        assert (project / path).read_bytes() == b"old"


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
        ("notes.txt", [{"oldText": "tea", "newText": "x"}], "Found 2 occurrences"),
        ("notes.txt", [{"oldText": "rum", "newText": "x"}], "Could not find the exact"),
        # One bad edit stops the good one too.
        ("notes.txt", [milk, {"oldText": "rum", "newText": ""}], "find edits[1]"),
        ("notes.txt", [{"oldText": "milk", "newText": "\ud800"}], "surrogates"),
        ("notes.txt", [], "edits must contain at least one replacement"),
        ("notes.txt", None, "edits: is required"),
        ("notes.txt", "milk", "edits: must be an array"),
        ("notes.txt", [milk, "milk"], "edits.1: must be an object"),
        ("notes.txt", [{"oldText": "milk"}], "edits.0.newText: must be a string"),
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
