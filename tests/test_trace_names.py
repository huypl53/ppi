"""The line of an audit entry in `/trace` says what an extension did, also if it is a path (#86)."""

import json
from pathlib import Path
from typing import Any

from fake_server import FakeServer, anthropic_reply
from test_builtin import put
from test_cli import run
from test_resume import user, write
from test_trace import traced

LONG = "/Users/somebody/Projects/a-rather-long-name-of-a-project-with-many-tools/extensions/for/gates"
NAME = "my_extension.py"
PATH = f"{LONG}/{NAME}"
assert len(PATH) > 100

CHANGED = "changed the messages that the model gets"


def audit(kind: str, extension: str | None, **more: Any) -> dict[str, Any]:
    data: dict[str, Any] = {"kind": kind, **more}
    if extension is not None:
        data["extension"] = extension
    return {"type": "custom", "customType": "ppi.audit", "data": data}


def lines(path: Path) -> list[str]:
    """The text of each entry, as the folded line of the page shows it."""
    return [
        block.get("text", block["type"])
        for event in traced(path)["events"]
        for [block] in [event["blocks"][:1]]
        if block
    ]


def test_a_path_is_named_by_its_last_part(tmp_path: Path) -> None:
    file = write(
        tmp_path / "a.jsonl",
        user("Go"),
        audit("context_changed", PATH),
        audit("tool_blocked", PATH, toolName="bash"),
    )
    assert lines(file)[1:] == [
        f"{NAME} {CHANGED}",
        f"{NAME} blocked a call of bash",
    ]


def test_the_whole_path_stays_in_the_opened_entry(tmp_path: Path) -> None:
    file = write(tmp_path / "a.jsonl", user("Go"), audit("context_changed", PATH))
    [event] = traced(file)["events"][1:]
    assert event["blocks"][0] == {"type": "text", "text": f"{NAME} {CHANGED}"}
    assert event["blocks"][1] == {
        "type": "data",
        "data": {"kind": "context_changed", "extension": PATH},
    }
    # What the page searches: every string of the entry.
    assert "a-rather-long-name-of-a-project" in json.dumps(event)


def test_a_directory_with_an_init_is_named_by_the_directory(tmp_path: Path) -> None:
    folder = f"{LONG}/my_gate_package/__init__.py"
    file = write(tmp_path / "a.jsonl", audit("tool_blocked", folder, toolName="bash"))
    assert lines(file) == ["my_gate_package blocked a call of bash"]


def test_a_path_is_named_by_its_last_part_however_it_was_given(tmp_path: Path) -> None:
    for name, expected in (
        ("./gate.py", "gate.py"),
        ("../extensions/gate.py", "gate.py"),
        ("~/projects/extensions/gate.py", "gate.py"),
        ("extensions/gate.py", "gate.py"),
        ("gate.py", "gate.py"),
        ("/Users/x/Gate Folder/__init__.py", "Gate Folder"),
        ("/Users/x/__init__.py", "x"),
        ("/gate.py", "gate.py"),
        ("//server/share/gate.py", "gate.py"),
        ("/__init__.py", "/__init__.py"),
    ):
        file = write(tmp_path / "a.jsonl", audit("context_changed", name))
        assert lines(file) == [f"{expected} {CHANGED}"], name


def test_names_that_are_no_path_stay_as_they_are(tmp_path: Path) -> None:
    for name, expected in (
        ("builtin:todo", "builtin:todo"),
        ("package:gate", "package:gate"),
        ("ppi._builtin.gate.register", "ppi._builtin.gate.register"),
        ("a name/with a slash", "a name/with a slash"),
    ):
        file = write(tmp_path / "a.jsonl", audit("context_changed", name))
        assert lines(file) == [f"{expected} {CHANGED}"], name


def test_an_entry_without_an_extension_is_as_before(tmp_path: Path) -> None:
    file = write(
        tmp_path / "a.jsonl",
        audit("run_aborted", None),
        audit("model_changed", None, by="parent"),
        audit("dialog", None, outcome="answered", answer=True),
    )
    assert lines(file) == [
        "The run was stopped",
        "The parent session chose the next model",
        "An extension asked: (the text is left out) (answered: true)",
    ]


def test_two_extensions_with_the_same_file_name_are_told_apart(
    tmp_path: Path,
) -> None:
    file = write(
        tmp_path / "a.jsonl",
        audit("context_changed", "/one/project/gate.py"),
        audit("context_changed", "/two/project/gate.py"),
    )
    events = traced(file)["events"]
    assert [e["blocks"][0]["text"] for e in events] == [f"gate.py {CHANGED}"] * 2
    assert [e["blocks"][1]["data"]["extension"] for e in events] == [
        "/one/project/gate.py",
        "/two/project/gate.py",
    ]


# With the real ppi


def test_the_page_of_a_run_names_the_extension_file(server: FakeServer) -> None:
    folder = (
        Path.home()
        / "projects/a-rather-long-name-of-a-project-with-many-tools/extensions/for/gates"
    )
    folder.mkdir(parents=True)
    gate = folder / NAME
    put(
        gate,
        """def extension(pi):
    @pi.on("context")
    def note(event, ctx):
        event["messages"][-1]["content"].append({"type": "text", "text": "[note]"})
        return {"messages": event["messages"]}
""",
    )
    assert len(str(gate)) > 100
    server.reply(*anthropic_reply("Done"))
    done = run("-p", "Go", "-e", str(gate), "-e", "builtin:trace")
    assert (done.returncode, done.stdout) == (0, "Done\n"), done.stderr
    [file] = (Path.home() / ".ppi" / "sessions").rglob("*.jsonl")
    texts = lines(file)
    assert f"{gate} {CHANGED}" not in texts
    assert texts.count(f"{NAME} {CHANGED}") == 1
    # The session file itself still has the whole path.
    saved = [json.loads(line) for line in file.read_text("utf-8").splitlines()]
    noted = [e["data"] for e in saved if e.get("customType") == "ppi.audit"]
    assert [d["extension"] for d in noted if d["kind"] == "context_changed"] == [
        str(gate)
    ]
