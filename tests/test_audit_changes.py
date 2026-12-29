"""With `auditChanges`, the audit also holds what an extension changed (#85)."""

import base64
import hashlib
import json
import random
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, anthropic_reply, anthropic_tools
from test_audit import AUDIT, SECRET, block, by, opened, write
from test_cli import run
from test_sessions import read_all
from test_trace import traced

from ppi import AgentSession, ExtensionAPI, SettingsError, fork_session
from ppi._audit import KnownChanges
from ppi._diff import difference

ON = {"auditChanges": True}
PNG = base64.b64encode(b"\x89PNG" + bytes(range(256)) * 4).decode()
PAGE = Path(__file__).parent.parent / "src/ppi/_builtin/trace/page"


def changes(source: AgentSession | Path, kind: str) -> list[dict[str, Any]]:
    """The entries of this kind, as in the file."""
    path = source if isinstance(source, Path) else source.session_file
    assert path
    found = [e for e in read_all(path) if e.get("customType") == "ppi.audit"]
    return [entry for entry in found if entry["data"]["kind"] == kind]


def parts(source: AgentSession | Path, kind: str) -> list[list[dict[str, Any]]]:
    return [entry["data"]["change"] for entry in changes(source, kind)]


def check_links(path: Path) -> int:
    """Each `sameAs` leads to texts, earlier on the branch. Returns how many there are."""
    held: dict[str, Any] = {}
    above: dict[str, set[str]] = {}
    count = 0
    for entry in read_all(path)[1:]:
        parent = entry["parentId"]
        above[entry["id"]] = above[parent] | {parent} if parent else set()
        data = entry.get("data") or {}
        for part in data.get("change", ()):
            if same := part.get("sameAs"):
                assert same["entryId"] in above[entry["id"]]
                source = held[same["entryId"]]
                assert source["kind"] == data["kind"]
                assert source["extension"] == data["extension"]
                assert "sameAs" not in source["change"][same["part"]]
                assert part.keys() == {"path", "sameAs"}
                count += 1
        held[entry["id"]] = data
    return count


def remind(pi: ExtensionAPI) -> None:
    @pi.on("context")
    def note(event: Any, ctx: Any) -> Any:
        event["messages"][-1]["content"].append({"type": "text", "text": "[note]"})
        return {"messages": event["messages"]}


def shorten(pi: ExtensionAPI) -> None:
    @pi.on("context")
    def old(event: Any, ctx: Any) -> None:
        for message in event["messages"][:-1]:
            if message["role"] == "toolResult":
                message["content"] = block("short")


def clean(pi: ExtensionAPI) -> None:
    @pi.on("tool_result")
    def result(event: Any, ctx: Any) -> Any:
        text = event["content"][0]["text"]
        return {"content": block(text.replace(SECRET, "[gone]"))}


def rounds(server: FakeServer, count: int, command: str = "echo {}") -> None:
    for number in range(count - 1):
        server.reply(*anthropic_tools(("bash", {"command": command.format(number)})))
    server.reply(*anthropic_reply("Done"))


# The comparison


def test_an_item_added_removed_or_moved_is_not_a_change_of_the_others() -> None:
    items = [{"role": "user", "content": block(f"text {i}")} for i in range(40)]
    new = {"role": "user", "content": block("new")}
    assert difference(items, [new, *items]) == [{"path": [0], "after": new}]
    assert difference(items, items[:3] + items[4:]) == [
        {"path": [3], "before": items[3]}
    ]
    assert difference(items, [items[9], *items[:9], *items[10:]]) == [
        {"path": [0], "after": items[9]},
        {"path": [9], "before": items[9]},
    ]
    # Also if they are all the same.
    assert difference(["a"] * 40, ["a"] * 41) == [{"path": [40], "after": "a"}]


def test_the_path_leads_into_the_item_that_was_changed() -> None:
    first = {"role": "user", "content": block("What is in the file?")}
    last = {"role": "toolResult", "toolCallId": "t1", "content": block("secret")}
    note = {"role": "user", "content": block("Remember")}
    before = {"messages": [first, last]}
    after = {
        "messages": [
            note,
            {**first, "content": [*first["content"], *block("[note]")]},
            {**last, "content": block("gone")},
        ]
    }
    assert difference(before, after) == [
        {"path": ["messages", 0], "after": note},
        {"path": ["messages", 1, "content", 1], "after": block("[note]")[0]},
        {
            "path": ["messages", 2, "content", 0, "text"],
            "before": "secret",
            "after": "gone",
        },
    ]


@pytest.mark.parametrize(
    ("before", "after", "part"),
    [
        ("a\nb\nc", "a\nb\nX\nc", {"line": 3, "after": "X"}),
        ("a\nb\nc", "a\nc", {"line": 2, "before": "b"}),
        ("a\nb\nc\nd", "a\nX\nY\nd", {"line": 2, "before": "b\nc", "after": "X\nY"}),
        ("a", "a\n", {"line": 2, "after": ""}),
        ("a\na", "a\na\na", {"line": 3, "after": "a"}),
        ("a\nb", "", {"line": 1, "before": "a\nb", "after": ""}),
        ("a", "b", {"before": "a", "after": "b"}),
        ("a", block("a"), {"before": "a", "after": block("a")}),
        ({}, [], {"before": {}, "after": []}),
        (1, True, {"before": 1, "after": True}),
        (None, 0, {"before": None, "after": 0}),
    ],
)
def test_one_place(before: object, after: object, part: dict[str, object]) -> None:
    assert difference({"x": before}, {"x": after}) == [{"path": ["x"], **part}]
    assert difference({"x": before}, {"x": before}) == []


def test_keys_and_the_order_of_keys() -> None:
    assert difference({"a": 1, "b": {"c": 2}}, {"b": {"c": 2}, "a": 1}) == []
    assert difference({"a": 1, "b": None}, {"b": None, "c": None}) == [
        {"path": ["a"], "before": 1},
        {"path": ["c"], "after": None},
    ]


@pytest.mark.parametrize(
    "image",
    [
        {"type": "image", "mimeType": "image/png", "data": PNG},
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": PNG},
        },
        {"type": "input_image", "image_url": f"data:image/png;base64,{PNG}"},
        {"type": "text", "text": f"See\n![x](data:image/png;x=y;base64,{PNG})"},
    ],
)
def test_no_base64_of_an_image(image: dict[str, Any]) -> None:
    content = base64.b64decode(PNG)
    told = f"[image/png, {len(content)} bytes, sha256 {hashlib.sha256(content).hexdigest()}]"
    other = json.loads(json.dumps(image).replace(PNG, base64.b64encode(b"x").decode()))
    for before, after in (
        ([image], []),
        ([], [image]),
        ([image], [other]),
        ([image], [{"type": "text", "text": "[image]"}]),
        ({"a": image, "data": 1}, {"data": 2}),
    ):
        [*found] = difference(before, after)
        assert told in json.dumps(found)
        assert PNG[:40] not in json.dumps(found)
    [part] = difference([image], [other])
    assert "[image/png, 1 bytes" in str(part["after"])


def apply(before: Any, found: list[Any]) -> Any:
    """Make the changes of the parts to a flat list."""
    kept = dict(enumerate(before))
    for part in found:
        if "after" not in part:
            del kept[part["path"][0]]
    result = list(kept.values())
    for part in found:
        [at] = part["path"]
        if "after" in part and "before" not in part:
            result.insert(at, part["after"])
        elif "after" in part:
            assert result[at] == part["before"]
            result[at] = part["after"]
    return result


def test_the_parts_lead_from_one_list_to_the_other() -> None:
    chance = random.Random(85)
    for _ in range(3000):
        before, after = (
            [chance.randrange(6) for _ in range(chance.randrange(9))] for _ in "ab"
        )
        assert apply(before, difference(before, after)) == after


def test_long_lists_do_not_take_seconds() -> None:
    """Of many equal items, of changed ones, and of messages of 50 KB."""
    text = "\n".join(f"{n} some text" for n in range(4000))
    long = [{"role": "user", "content": block(f"{n}\n{text}")} for n in range(200)]
    noted = [*long[:-1], {**long[-1], "content": [*block("x"), *long[-1]["content"]]}]
    chance = random.Random(85)
    few = [chance.randrange(3) for _ in range(20_000)]
    for before, after in (
        (long, noted),
        (long, [{**m, "content": block("short")} for m in long]),
        (few, few[::-1]),
        (list(range(20_000)), [n + n % 2 for n in range(20_000)]),
    ):
        start = time.perf_counter()
        assert difference(before, after)
        # It takes a tenth of that, but the computer can be busy.
        assert time.perf_counter() - start < 2


def test_the_documented_example() -> None:
    [example] = re.findall(r"```json\n(.*?)```", AUDIT.read_text("utf-8"), re.DOTALL)
    file = "".join(f"line {n}\n" for n in range(1, 7)) + "password: "
    question, note = block("Go"), block("[note] open items: 3")
    before = [
        {"content": question},
        {"content": block("Yes")},
        {"content": block(file + SECRET)},
        {"content": block("Yes")},
        {"content": question},
    ]
    after = [
        {"content": block("Stop")},
        before[1],
        {"content": block(file + "[gone]")},
        before[3],
        {"content": question + note},
    ]
    known = {"path": [], "before": "Go", "after": "Stop"}
    data = {"kind": "context_changed", "extension": "x", "change": [known]}
    entry = {"type": "custom", "customType": "ppi.audit", "id": "1f0c2a9b"}
    found = KnownChanges().refer(
        [entry | {"data": data}],
        "context_changed",
        "x",
        difference({"messages": before}, {"messages": after}),
    )
    assert found == json.loads(example)


# In a session


async def test_without_the_option_nothing_is_told(server: FakeServer) -> None:
    rounds(server, 2, f"echo {SECRET}")
    async with await opened(clean, remind) as session:
        await session.prompt("Go")
        [patched] = changes(session, "tool_result_patched")
        assert patched["data"].keys() == {
            *("kind", "extension", "event", "toolCallId", "toolName"),
        }
        for entry in changes(session, "context_changed"):
            assert entry["data"].keys() == {"kind", "extension", "event"}


async def test_each_kind_has_its_change(server: FakeServer) -> None:
    def everything(pi: ExtensionAPI) -> None:
        pi.on("input")(lambda event, ctx: {"action": "transform", "text": "Walk"})

        @pi.on("before_agent_start")
        def start(event: Any, ctx: Any) -> Any:
            lines = [*(f"line {n}" for n in range(500))]
            if event["systemPrompt"] == "\n".join(lines):
                lines.insert(250, "one more")
            return {"systemPrompt": "\n".join(lines)}

        pi.on("before_agent_start")(start)

        @pi.on("tool_call")
        def call(event: Any, ctx: Any) -> None:
            event["input"]["command"] = "echo new"

        @pi.on("before_provider_request")
        def request(event: Any, ctx: Any) -> None:
            event["payload"]["metadata"] = {"user_id": "me"}

        @pi.on("message_end")
        def message(event: Any, ctx: Any) -> Any:
            if event["message"]["role"] == "assistant":
                content = event["message"]["content"]
                if content[0]["type"] == "text":
                    return {"message": event["message"] | {"content": block("Bye")}}

    rounds(server, 2, "echo old")
    async with await opened(everything, clean, settings=ON) as session:
        await session.prompt("Go")
    assert parts(session, "input_rewritten") == [
        [{"path": ["text"], "before": "Go", "after": "Walk"}]
    ]
    assert parts(session, "system_prompt_changed")[1] == [
        {"path": ["systemPrompt"], "line": 251, "after": "one more"}
    ]
    assert parts(session, "tool_input_changed") == [
        [{"path": ["command"], "before": "echo old", "after": "echo new"}]
    ]
    assert parts(session, "message_replaced") == [
        [{"path": ["content", 0, "text"], "before": "Done", "after": "Bye"}]
    ]
    first, second = changes(session, "request_changed")
    assert first["data"]["change"] == [
        {"path": ["metadata"], "after": {"user_id": "me"}}
    ]
    assert second["data"]["change"] == [
        {"path": ["metadata"], "sameAs": {"entryId": first["id"], "part": 0}}
    ]
    # A handler that changes nothing.
    assert changes(session, "tool_result_patched") == []


async def test_a_note_in_each_request_is_saved_once(server: FakeServer) -> None:
    rounds(server, 30)
    async with await opened(remind, settings=ON) as session:
        await session.prompt("Go")
        assert session.session_file
        assert check_links(session.session_file) == 29
    found = parts(session, "context_changed")
    assert [part["path"] for [part] in found][:2] == [
        ["messages", 0, "content", 1],
        ["messages", 2, "content", 1],
    ]
    assert found[0][0]["after"] == {"type": "text", "text": "[note]"}


async def test_each_shortened_result_is_saved_once(server: FakeServer) -> None:
    rounds(server, 8, "echo long; echo result-$(({} + 100))")
    async with await opened(shorten, settings=ON) as session:
        await session.prompt("Go")
        assert session.session_file
        assert check_links(session.session_file) == sum(range(6))
    text = json.dumps(parts(session, "context_changed"))
    assert [text.count(f"result-{n + 100}") for n in range(8)] == [1] * 6 + [0, 0]


async def test_each_extension_has_its_own_change(server: FakeServer) -> None:
    def suffix(pi: ExtensionAPI) -> None:
        @pi.on("tool_result")
        def add(event: Any, ctx: Any) -> Any:
            return {"content": block(event["content"][0]["text"].strip() + "!")}

    rounds(server, 2, f"printf {SECRET}")
    async with await opened(clean, suffix, settings=ON) as session:
        await session.prompt("Go")
    path = ["content", 0, "text"]
    first, second = changes(session, "tool_result_patched")
    assert first["data"]["extension"] == by(clean)
    assert first["data"]["change"] == [
        {"path": path, "before": SECRET, "after": "[gone]"}
    ]
    assert second["data"]["extension"] == by(suffix)
    assert second["data"]["change"] == [
        {"path": path, "before": "[gone]", "after": "[gone]!"}
    ]


async def test_same_change_after_a_reload_a_resume_and_a_fork(
    server: FakeServer,
) -> None:
    def texts(path: Path) -> int:
        found = parts(path, "context_changed")
        return sum("after" in part for change in found for part in change)

    async with await opened(remind, settings=ON) as session:
        for prompt in ("One", "Two"):
            server.reply(*anthropic_reply("Yes"))
            await session.prompt(prompt)
            await session.reload()
        file = session.session_file
        assert file
    assert (check_links(file), texts(file)) == (1, 1)
    second = [e for e in read_all(file) if e.get("message", {}).get("role") == "user"]
    for entry_id, links, held in ((None, 2, 1), (second[1]["id"], 1, 1)):
        copy = fork_session(file, entry_id)
        server.reply(*anthropic_reply("Yes"))
        async with await opened(remind, settings=ON, session_file=copy) as session:
            await session.prompt("Three")
        assert (check_links(copy), texts(copy)) == (links, held)
    # From the first message, so without the entry that has the text.
    copy = fork_session(file, second[0]["id"])
    server.reply(*anthropic_reply("Yes"))
    async with await opened(remind, settings=ON, session_file=copy) as session:
        await session.prompt("Three")
    assert (check_links(copy), texts(copy)) == (0, 1)


async def test_same_change_on_another_branch_is_saved_again(
    server: FakeServer,
) -> None:
    """As after pi's `/tree`, where the conversation goes on from an earlier entry."""
    server.reply(*anthropic_reply("Yes"))
    async with await opened(remind, settings=ON) as session:
        await session.prompt("One")
        file = session.session_file
        assert file
    before = next(e for e in read_all(file) if e.get("message", {}).get("role"))
    back = {"type": "custom", "customType": "x", "id": "back", "timestamp": "2026"}
    with file.open("a", encoding="utf-8") as lines:
        lines.write(json.dumps(back | {"parentId": before["id"]}) + "\n")
    for expected in (0, 1):
        server.reply(*anthropic_reply("Yes"))
        async with await opened(remind, settings=ON, session_file=file) as session:
            await session.prompt("Again")
        assert check_links(file) == expected


async def test_a_child_session_has_changes_of_its_own(server: FakeServer) -> None:
    def parent(pi: ExtensionAPI) -> None:
        @pi.register_command("child")
        async def child(arguments: str, ctx: Any) -> None:
            async with await pi.create_child_session(session_dir=ctx.cwd) as session:
                files.append(session.session_file)
                await session.prompt("Go")

    files: list[Path | None] = []
    server.reply(*anthropic_reply("Yes"))
    server.reply(*anthropic_reply("Yes"))
    async with await opened(parent, remind, settings=ON) as session:
        await session.prompt("Go")
        await session.prompt("/child")
        files.append(session.session_file)
    assert len(files) == 2
    for file in files:
        assert file
        assert check_links(file) == 0
        [[part]] = parts(file, "context_changed")
        assert part["after"] == {"type": "text", "text": "[note]"}


async def test_a_value_that_is_nested_too_deeply_is_only_named(
    server: FakeServer,
) -> None:
    def nest(pi: ExtensionAPI) -> None:
        @pi.on("tool_result")
        def result(event: Any, ctx: Any) -> Any:
            deep: Any = 1
            for _ in range(1500):
                deep = [deep]
            return {"details": {"deep": deep}}

    rounds(server, 2)
    async with await opened(nest, settings=ON) as session:
        await session.prompt("Go")
    [entry] = changes(session, "tool_result_patched")
    assert "change" not in entry["data"]


async def test_what_was_taken_out_is_only_in_the_change(server: FakeServer) -> None:
    branch: list[Any] = []
    seen: list[Any] = []

    def look(pi: ExtensionAPI) -> None:
        @pi.on("agent_end")
        def end(event: Any, ctx: Any) -> None:
            branch.extend(ctx.session.get_branch())

        for name in ("context", "before_provider_request", "message_end", "turn_end"):
            pi.on(name)(lambda event, ctx: seen.append(event) or None)

    write("secret.txt", SECRET)
    server.reply(*anthropic_tools(("read", {"path": "secret.txt"})))
    server.reply(*anthropic_reply("Done"))
    events: list[Any] = []
    async with await opened(
        clean, look, settings=ON, on_event=events.append
    ) as session:
        await session.prompt("Go")
        assert session.session_file
        file = session.session_file
    lines = file.read_text("utf-8").splitlines()
    [line] = [line for line in lines if SECRET in line]
    entry = json.loads(line)
    del entry["data"]["change"]
    assert SECRET not in json.dumps(entry)
    assert entry["data"] in [e.get("data") for e in branch]
    # The event of the tool itself has it, as it does without the option.
    kept = [e for e in events if not e["type"].startswith("tool_execution")]
    for value in (branch, seen, kept, [r.body for r in server.requests]):
        assert value
        assert SECRET not in json.dumps(value)


# The setting


def test_a_value_that_is_neither_true_nor_false_is_an_error() -> None:
    path = Path.home() / ".ppi" / "settings.json"
    path.parent.mkdir()
    path.write_text('{"auditChanges": "yes"}', encoding="utf-8")
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert (
        result.stderr == f"Could not use {path}: auditChanges must be true or false.\n"
    )


async def test_the_sdk_refuses_the_same_value() -> None:
    with pytest.raises(SettingsError, match="auditChanges must be true or false"):
        await opened(settings={"auditChanges": 1})


# The page

DRAW = """
class Node {
  constructor(tag) { this.tag = tag; this.childNodes = []; this.on = {}; this.dataset = {}; this.attributes = {}; }
  setAttribute(name, value) { this.attributes[name] = value; if (name === 'open') this.open = true; }
  addEventListener(name, act) { this.on[name] = act; }
  append(...nodes) { this.childNodes.push(...nodes); }
  get all() { return this.childNodes.flatMap((n) => (n instanceof Node ? [n, ...n.all] : [])); }
  querySelectorAll(wanted) { return this.all.filter((n) => '.' + n.className === wanted); }
  tree() { return [this.tag, this.attributes, ...this.childNodes.map((n) => (n instanceof Node ? n.tree() : String(n)))]; }
}
globalThis.document = { createElement: (tag) => new Node(tag) };
const { drawEvent } = await import(process.argv[1]);
let text = '';
for await (const piece of process.stdin) text += piece;
const drawn = JSON.parse(text).events.map((ev) => {
  const node = drawEvent(ev, true), folds = node.all.filter((n) => n.tag === 'details');
  const closed = node.tree();
  folds[0]?.on.toggle?.();
  return { open: folds.some((n) => n.open), closed, opened: node.tree() };
});
console.log(JSON.stringify(drawn));
"""


def texts_of(tree: Any) -> list[str]:
    if isinstance(tree, str):
        return [tree]
    return [text for child in tree[2:] for text in texts_of(child)]


def tags_of(tree: Any) -> list[Any]:
    if isinstance(tree, str):
        return []
    return [(tree[0], tree[1]), *(tag for child in tree[2:] for tag in tags_of(child))]


def test_the_page_shows_a_change_as_text(tmp_path: Path) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("no Node.js to run the script of the page")
    script = "<script>alert(1)</script>"
    note = {"kind": "context_changed", "extension": "x", "event": "context"}
    held = {"path": ["messages", 4, "content"], "line": 7}
    changed = [
        [held | {"before": script, "after": ""}],
        [{"path": ["messages", 6], "sameAs": {"entryId": "e0", "part": 0}}],
        [{"path": ["messages", 6], "sameAs": {"entryId": "gone", "part": 0}}],
    ]
    entries = [
        {"type": "custom", "customType": "ppi.audit", "id": f"e{n}", "data": data}
        for n, data in enumerate([*({**note, "change": c} for c in changed), note])
    ]
    header = {"type": "session", "version": 3, "id": "s", "cwd": "/"}
    file = tmp_path / "a.jsonl"
    file.write_text("".join(json.dumps(e) + "\n" for e in [header, *entries]))
    page = traced(file)
    assert [b["type"] for b in page["events"][3]["blocks"]] == ["text", "data"]
    assert [b["type"] for b in page["events"][1]["blocks"]] == [
        "text",
        "change",
        "data",
    ]
    done = subprocess.run(
        [node, "--input-type=module", "-e", DRAW, str(PAGE / "content.js")],
        input=json.dumps(page),
        check=True,
        capture_output=True,
        text=True,
    )
    first, same, lost, plain = json.loads(done.stdout)
    assert not any(event["open"] for event in (first, same, lost, plain))
    shown = ["− Removed", script, "+ Added", "(empty)"]
    for event, path in ((first, "messages[4].content"), (same, "messages[6]")):
        texts = texts_of(event["opened"])
        at = texts.index(path)
        assert texts[at + 1] == " from line 7"
        assert [text for text in texts[at:] if text in shown] == shown
        tags = tags_of(event["opened"])
        assert {"del", "ins"} <= {tag for tag, _ in tags}
        assert "script" not in {tag for tag, _ in tags}
        assert script not in json.dumps([attributes for _, attributes in tags])
    # Only once somebody opens it, because many can refer to the same long text.
    assert script not in texts_of(same["closed"])
    assert ", which this file does not have" in texts_of(lost["opened"])
    assert not {"del", "ins"} & {tag for tag, _ in tags_of(plain["opened"])}
