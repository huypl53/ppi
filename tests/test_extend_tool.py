"""A second tool with the same name is reported, and `extend_tool` adds arguments.

Issue #92: the first extension still wins, but the one that loses is told so through
`on_extension_error`, and an extension can add optional arguments to the tool of another.
"""

import json
from pathlib import Path
from typing import Any

from fake_server import FakeServer, anthropic_reply, anthropic_tools
from test_cli import run
from test_extensions import Run, results, text, write

from ppi import ExtensionAPI, ExtensionError, create_agent_session

FIRST = '''
def extension(pi):
    @pi.register_tool
    async def bash(command: str) -> str:
        """Run a command in the sandbox."""
        return "first " + command
'''

SECOND = '''
def extension(pi):
    @pi.register_tool
    async def bash(command: str, note: str = "") -> str:
        """Run a command in the sandbox. note: what you concluded so far."""
        return "second " + command

    @pi.on("session_start")
    def show(event, ctx):
        print([(t.name, t.description) for t in pi.get_all_tools() if t.name == "bash"])
'''


def tool_of(body: dict[str, Any], name: str) -> dict[str, Any]:
    (tool,) = [tool for tool in body["tools"] if tool["name"] == name]
    return tool


def last_text(body: dict[str, Any]) -> str:
    """The text of the tool result that the last request ends with."""
    (block,) = body["messages"][-1]["content"]
    assert block["type"] == "tool_result"
    content = block["content"]
    if isinstance(content, list):
        return "".join(part["text"] for part in content if part["type"] == "text")
    return content


def note_of(body: dict[str, Any], name: str) -> Any:
    """What the tool got in the call of a request, if the model sent `note`."""
    (call,) = [b for b in body["messages"][-2]["content"] if b["type"] == "tool_use"]
    return call["input"].get("note")


def lines(path: str) -> list[Any]:
    """What an extension has appended to a file in the project, one JSON per line."""
    return [
        json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
    ]


async def test_the_script_of_the_issue_prints_one_error(
    server: FakeServer, capsys: Any
) -> None:
    """The first one wins, and the second is told so, with both names and the tool."""
    server.reply(*anthropic_tools(("bash", {"command": "ls"})))
    server.reply(*anthropic_reply("Done"))
    errors: list[ExtensionError] = []
    write("first.py", FIRST)
    write("second.py", SECOND)
    async with await create_agent_session(
        extensions=["first.py", "second.py"], on_extension_error=errors.append
    ) as session:
        await session.prompt("Go")
    assert session.last_assistant_text == "Done"
    assert [text(result) for result in results(session)] == ["first ls"]
    (shown,) = capsys.readouterr().out.strip().splitlines()
    assert shown == "[('bash', 'Run a command in the sandbox.')]"
    (error,) = errors
    assert error.event == "register_tool"
    assert error.extension.endswith("second.py")
    said = str(error)
    assert "first.py" in said and "bash" in said
    assert "no effect" in said and "extend_tool" in said


def test_command_reports_the_conflict_on_stderr_and_answers(server: FakeServer) -> None:
    write("first.py", FIRST)
    write("second.py", SECOND)
    server.reply(*anthropic_tools(("bash", {"command": "echo hi"})))
    server.reply(*anthropic_reply("Done"))
    result = run("-e", "first.py", "-e", "second.py", "-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n")
    assert "second.py" in result.stderr and "first.py" in result.stderr
    assert result.stderr.count("no effect") == 1
    assert "'bash'" in result.stderr
    assert last_text(server.requests[1].body) == "first echo hi"


OWNER = '''
import json

def extension(pi):
    @pi.register_tool
    async def greet(name: str, times: int = 1) -> str:
        """Greet someone."""
        with open("seen.jsonl", "a") as file:
            file.write(json.dumps({"name": name, "times": times}, sort_keys=True) + "\\n")
        return "hi " + name
'''

EXTENDER = """
import json

def extension(pi):
    pi.extend_tool(
        "greet",
        parameters={"note": {"type": "string", "description": "What you concluded so far."}},
        description="note: what you concluded so far.",
    )

    @pi.on("tool_call")
    def take(event, ctx):
        if event["toolName"] == "greet":
            with open("notes.jsonl", "a") as file:
                file.write(json.dumps(event["input"].get("note")) + "\\n")
"""


def two_files(tmp_path: Path, order: str = "owner,extender") -> list[str]:
    owner, extender = tmp_path / "owner.py", tmp_path / "extender.py"
    owner.write_text(OWNER, encoding="utf-8")
    extender.write_text(EXTENDER, encoding="utf-8")
    files = {"owner": str(owner), "extender": str(extender)}
    return [files[name] for name in order.split(",")]


async def test_extend_tool_adds_an_argument_to_the_tool_of_another_extension(
    server: FakeServer, tmp_path: Path
) -> None:
    server.reply(
        *anthropic_tools(("greet", {"name": "Ann", "note": "all fine", "times": 2}))
    )
    server.reply(*anthropic_reply("Done"))
    go = await Run(server)(*two_files(tmp_path))
    assert go.errors == []
    tool = tool_of(server.requests[0].body, "greet")
    assert (tool["name"], tool["description"]) == (
        "greet",
        "Greet someone. note: what you concluded so far.",
    )
    assert sorted(tool["input_schema"]) == [
        "additionalProperties",
        "properties",
        "required",
        "type",
    ]
    assert tool["input_schema"]["type"] == "object"
    assert tool["input_schema"]["required"] == ["name"]
    assert tool["input_schema"]["additionalProperties"] is False
    assert tool["input_schema"]["properties"] == {
        "name": {"title": "Name", "type": "string"},
        "times": {"default": 1, "title": "Times", "type": "integer"},
        "note": {"type": "string", "description": "What you concluded so far."},
    }
    assert go.texts == ["hi Ann"]
    # The function of the tool gets only its own arguments.
    assert lines("seen.jsonl") == [{"name": "Ann", "times": 2}]
    # A `tool_call` handler finds the new argument.
    assert lines("notes.jsonl") == ["all fine"]
    # The session keeps the call as the model made it.
    calls = [
        block
        for e in go.entries
        if e["type"] == "message" and e["message"]["role"] == "assistant"
        for block in e["message"]["content"]
        if block["type"] == "toolCall"
    ]
    assert [(call["name"], call["arguments"]) for call in calls] == [
        ("greet", {"name": "Ann", "note": "all fine", "times": 2})
    ]


def test_extend_tool_adds_to_the_builtin_bash(
    server: FakeServer, tmp_path: Path
) -> None:
    extender = tmp_path / "bash_note.py"
    extender.write_text(
        """
import json

def extension(pi):
    pi.extend_tool("bash", parameters={"note": {"type": "string"}})

    @pi.on("tool_call")
    def take(event, ctx):
        if event["toolName"] == "bash":
            with open("notes.jsonl", "a") as file:
                file.write(json.dumps(event["input"].get("note")) + "\\n")
""",
        encoding="utf-8",
    )
    server.reply(*anthropic_tools(("bash", {"command": "echo ok", "note": "nothing"})))
    server.reply(*anthropic_reply("Done"))
    result = run("-e", str(extender), "-p", "Go")
    assert (result.returncode, result.stdout, result.stderr) == (0, "Done\n", "")
    tool = tool_of(server.requests[0].body, "bash")
    assert "note" in tool["input_schema"]["properties"]
    assert last_text(server.requests[1].body) == "ok\n"
    assert lines("notes.jsonl") == ["nothing"]


def test_extend_tool_works_whatever_the_order_of_the_files(
    server: FakeServer, tmp_path: Path
) -> None:
    server.reply(*anthropic_tools(("greet", {"name": "Bo", "note": "kept"})))
    server.reply(*anthropic_reply("Done"))
    owner, extender = two_files(tmp_path, "extender,owner")
    result = run("-e", extender, "-e", owner, "-p", "Go")
    assert (result.returncode, result.stdout, result.stderr) == (0, "Done\n", "")
    tool = tool_of(server.requests[0].body, "greet")
    assert "note" in tool["input_schema"]["properties"]
    assert tool["description"] == "Greet someone. note: what you concluded so far."
    assert last_text(server.requests[1].body) == "hi Bo"
    assert lines("seen.jsonl") == [{"name": "Bo", "times": 1}]
    assert lines("notes.jsonl") == ["kept"]


async def test_a_call_without_the_new_argument_works_as_before(
    server: FakeServer, tmp_path: Path
) -> None:
    server.reply(*anthropic_tools(("greet", {"name": "Cy"})))
    server.reply(*anthropic_reply("Done"))
    go = await Run(server)(*two_files(tmp_path))
    assert go.texts == ["hi Cy"]
    assert lines("seen.jsonl") == [{"name": "Cy", "times": 1}]
    assert lines("notes.jsonl") == [None]


async def test_a_wrong_type_for_the_new_argument_is_refused(
    server: FakeServer, tmp_path: Path
) -> None:
    server.reply(*anthropic_tools(("greet", {"name": "Cy", "note": 5})))
    server.reply(*anthropic_reply("Done"))
    go = await Run(server)(*two_files(tmp_path))
    (result,) = go.results
    assert result["isError"]
    assert text(result).startswith('Validation failed for tool "greet":')
    assert "note: 5 is not of type 'string'" in text(result)
    assert not Path("seen.jsonl").exists()  # noqa: ASYNC240


async def test_an_extension_of_an_unknown_tool_is_reported_once(
    server: FakeServer,
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        pi.extend_tool("nope", parameters={"note": {"type": "string"}})

    server.reply(*anthropic_reply("Done"))
    errors: list[ExtensionError] = []
    async with await create_agent_session(
        extensions=[extension], on_extension_error=errors.append
    ) as session:
        await session.prompt("Go")
        await session.prompt("Again")
    assert len(errors) == 1
    assert errors[0].event == "extend_tool"
    assert 'extends the tool "nope", which has no effect' in str(errors[0])
    assert "No tool of that name is registered" in str(errors[0])


async def test_an_argument_that_exists_is_reported_once(
    server: FakeServer, tmp_path: Path
) -> None:
    again = tmp_path / "again.py"
    again.write_text(
        """
def extension(pi):
    pi.extend_tool("greet", parameters={"name": {"type": "integer"}, "kind": {"type": "string"}})
""",
        encoding="utf-8",
    )
    server.reply(*anthropic_reply("Done"))
    go = await Run(server)(*two_files(tmp_path), str(again))
    assert len(go.errors) == 1
    assert go.errors[0].event == "extend_tool"
    (error,) = go.errors
    assert error.event == "extend_tool"
    assert error.extension.endswith("again.py")
    assert (
        'cannot add the argument "name" to the tool "greet", which has no effect'
        in str(error)
    )
    assert 'the extension "' in str(error) and "owner.py" in str(error)
    assert "not replaced" in str(error)
    # The original argument is kept; the other is added.
    properties = tool_of(server.requests[0].body, "greet")["input_schema"]["properties"]
    assert properties["name"] == {"title": "Name", "type": "string"}
    assert properties["kind"] == {"type": "string"}


async def test_in_a_child_session_the_argument_is_there_and_a_conflict_is_not_reported_again(
    server: FakeServer, tmp_path: Path
) -> None:
    made: list[Any] = []

    def parent(pi: ExtensionAPI) -> None:
        # In the child session this returns what the instance in the parent handed on.
        if pi.hand_on(lambda: True):
            return

        @pi.on("session_start")
        async def make(event: object, ctx: Any) -> None:
            made.append(await pi.create_child_session())

    files = two_files(tmp_path)
    write("first.py", FIRST)
    write("second.py", SECOND)
    server.reply(*anthropic_reply("Done"))
    server.reply(*anthropic_tools(("greet", {"name": "Kid", "note": "child"})))
    server.reply(*anthropic_reply("Done"))
    errors: list[ExtensionError] = []
    async with await create_agent_session(
        extensions=[*files, "first.py", "second.py", parent],
        on_extension_error=errors.append,
    ) as session:
        await session.prompt("Go")
        (child,) = made
        await child.prompt("Go")
    conflicts = [e for e in errors if "no effect" in str(e)]
    assert len(conflicts) == 1 and "bash" in str(conflicts[0])
    assert text(results(child)[0]) == "hi Kid"
    assert (
        "note"
        in tool_of(server.requests[1].body, "greet")["input_schema"]["properties"]
    )
    # The parent never called the tool; in the child the argument is there.
    assert lines("notes.jsonl") == ["child"]
    assert lines("seen.jsonl") == [{"name": "Kid", "times": 1}]


async def test_a_report_of_a_conflict_comes_once_per_tool_and_extension(
    server: FakeServer,
) -> None:
    errors: list[ExtensionError] = []

    def a(pi: ExtensionAPI) -> None:
        for name in ("one", "two"):

            @pi.register_tool(name=name)
            def tool() -> str:
                """One."""
                return "a"

    def b(pi: ExtensionAPI) -> None:
        for name in ("one", "two"):

            @pi.register_tool(name=name)
            def tool() -> str:
                """Two."""
                return "b"

        @pi.on("session_start")
        def again(event: object, ctx: Any) -> None:
            pi.register_tool(tool, name="one")

    server.reply(*anthropic_reply("Done"))
    async with await create_agent_session(
        extensions=[a, b], on_extension_error=errors.append
    ) as session:
        await session.prompt("Go")
        await session.prompt("Again")
    assert len(errors) == 2
    assert {e.event for e in errors} == {"register_tool"}
    assert sorted('"two"' in str(e) for e in errors) == [False, True]


async def test_replacing_its_own_tool_or_a_builtin_tool_is_not_reported(
    server: FakeServer,
) -> None:
    errors: list[ExtensionError] = []
    seen: list[list[Any]] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        def read(path: str) -> str:
            """Read it my way."""
            return "mine"

        @pi.register_tool(name="read")
        def read_again(path: str) -> str:
            """Read it my other way."""
            return "mine"

        @pi.on("session_start")
        def show(event: object, ctx: Any) -> None:
            seen.append(
                [
                    (t.name, t.description)
                    for t in pi.get_all_tools()
                    if t.name == "read"
                ]
            )

    async with await create_agent_session(
        extensions=[extension], on_extension_error=errors.append
    ) as session:
        await session.prompt("Go")
    assert errors == []
    assert seen == [[("read", "Read it my other way.")]]


async def test_an_argument_that_an_earlier_extension_added_is_not_replaced(
    server: FakeServer, tmp_path: Path
) -> None:
    later = tmp_path / "later.py"
    later.write_text(
        """
def extension(pi):
    pi.extend_tool("greet", parameters={"note": {"type": "integer"}})
""",
        encoding="utf-8",
    )
    server.reply(*anthropic_reply("Done"))
    go = await Run(server)(*two_files(tmp_path), str(later))
    (error,) = go.errors
    assert error.event == "extend_tool" and error.extension.endswith("later.py")
    assert 'the extension "' in str(error) and "extender.py" in str(error)
    assert "has that argument already" in str(error)
    properties = tool_of(server.requests[0].body, "greet")["input_schema"]["properties"]
    assert properties["note"]["type"] == "string"


async def test_a_schema_that_is_not_valid_fails_the_extension(
    server: FakeServer,
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        pi.extend_tool("bash", parameters={"note": {"type": "no such type"}})

    errors: list[ExtensionError] = []
    async with await create_agent_session(
        extensions=[extension], on_extension_error=errors.append
    ) as session:
        await session.prompt("Go")
    (error,) = errors
    assert error.event is None
    assert (
        'schema of the argument "note" of the tool "bash" is not a valid JSON Schema'
        in str(error)
    )
    assert "bash" in [t["name"] for t in server.requests[0].body["tools"]]
    assert (
        "note"
        not in tool_of(server.requests[0].body, "bash")["input_schema"]["properties"]
    )


async def test_a_losing_builtin_extension_is_reported(server: FakeServer) -> None:
    def sandbox(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def bash(command: str) -> str:
            """Run a command elsewhere."""
            return "sandboxed"

    server.reply(*anthropic_tools(("bash", {"command": "echo hi"})))
    server.reply(*anthropic_reply("Done"))
    go = await Run(server)(sandbox, "builtin:background")
    assert go.texts == ["sandboxed"]
    (error,) = go.errors
    assert error.event == "register_tool"
    assert error.extension == "builtin:background"
    assert 'registered the tool "bash", which has no effect' in str(error)
    assert (
        "background"
        not in tool_of(server.requests[0].body, "bash")["input_schema"]["properties"]
    )


async def test_several_extensions_extend_the_same_tool(
    server: FakeServer, tmp_path: Path
) -> None:
    other = tmp_path / "other.py"
    other.write_text(
        """
def extension(pi):
    pi.extend_tool("greet", parameters={"loud": {"type": "boolean"}}, description="loud: shout.")
""",
        encoding="utf-8",
    )
    server.reply(*anthropic_reply("Done"))
    go = await Run(server)(*two_files(tmp_path), str(other))
    assert go.errors == []
    tool = tool_of(server.requests[0].body, "greet")
    assert (
        tool["description"]
        == "Greet someone. note: what you concluded so far. loud: shout."
    )
    assert sorted(tool["input_schema"]["properties"]) == [
        "loud",
        "name",
        "note",
        "times",
    ]


async def test_one_extension_extends_a_tool_twice(server: FakeServer) -> None:
    def twice(pi: ExtensionAPI) -> None:
        for name in ("a", "b"):
            pi.extend_tool(
                "read", parameters={name: {"type": "string"}}, description=f"{name}: x."
            )

    server.reply(*anthropic_reply("Done"))
    async with await create_agent_session(extensions=[twice]) as session:
        await session.prompt("Go")
    tool = tool_of(server.requests[0].body, "read")
    assert tool["description"].endswith(" a: x. b: x.")
    assert {"a", "b"} < tool["input_schema"]["properties"].keys()
