import asyncio
import json
import math
import os
import subprocess
import threading
from collections.abc import Sequence
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Annotated, Any

import pytest
from fake_server import FakeServer, anthropic_reply, anthropic_tools
from pydantic import AfterValidator, BaseModel, Field, field_validator
from test_cli import PPI, run

from ppi import (
    AgentEvent,
    AgentSession,
    CancelSignal,
    Extension,
    ExtensionAPI,
    ExtensionContext,
    ExtensionError,
    SessionClosedError,
    ToolCallEvent,
    ToolContext,
    ToolExecutionEnd,
    ToolExecutionStart,
    ToolExecutionUpdate,
    ToolResult,
    ToolResultEvent,
    ToolResultMessage,
    ToolResultPatch,
    Usage,
    create_agent_session,
)

type Call = tuple[str, dict[str, Any] | str]

USAGE: Usage = {
    "input": 1,
    "output": 2,
    "cacheRead": 0,
    "cacheWrite": 0,
    "totalTokens": 3,
    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0.5},
}


def fail(event: object, ctx: ExtensionContext) -> Any:
    raise ZeroDivisionError


def write(name: str, source: str) -> None:
    Path(name).write_text(source, encoding="utf-8")


def ran() -> bool:
    """Whether the command `touch ran` has run."""
    return Path("ran").exists()


class Run:
    """One prompt in which the model makes the given calls, one reply per batch."""

    def __init__(self, server: FakeServer, *batches: Sequence[Call]) -> None:
        self.server = server
        self.errors: list[ExtensionError] = []
        self.events: list[AgentEvent] = []
        self.entries: list[dict[str, Any]] = []
        self.results: list[ToolResultMessage] = []
        for number, batch in enumerate(batches):
            server.reply(*anthropic_tools(*batch, first_id=10 * number))
        server.reply(*anthropic_reply("Done"))

    async def __call__(self, *extensions: Extension | str | Path) -> "Run":
        async with await create_agent_session(
            extensions=extensions, on_extension_error=self.errors.append
        ) as session:
            session.subscribe(self.events.append)
            await session.prompt("Go")
            assert session.last_assistant_text == "Done"
            self.results = results(session)
            assert session.session_file
        lines = session.session_file.read_text("utf-8").splitlines()
        self.entries = [json.loads(line) for line in lines]
        return self

    @property
    def texts(self) -> list[str]:
        return [text(result) for result in self.results]

    def tool(self, name: str, request: int = 0) -> dict[str, Any]:
        """How the model was told about a tool."""
        tools = self.server.requests[request].body["tools"]
        (tool,) = [tool for tool in tools if tool["name"] == name]
        return tool


def results(session: AgentSession) -> list[ToolResultMessage]:
    return [m for m in session.messages if m["role"] == "toolResult"]


def text(result: ToolResultMessage) -> str:
    return "".join(block["text"] for block in result["content"])


async def test_model_calls_a_typed_function(server: FakeServer) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        def repeat(
            word: Annotated[str, Field(description="What to say")],
            ctx: ToolContext,
            times: int = 2,
        ) -> str:
            """Repeat a word."""
            return f"{ctx.call_id} in {ctx.cwd}: {word * times}"

    go = await Run(server, [("repeat", {"word": "ha"})])(extension)
    assert go.texts == [f"toolu_0 in {os.getcwd()}: haha"]
    assert not go.results[0]["isError"]
    assert not go.errors
    tool = go.tool("repeat")
    assert tool["description"] == "Repeat a word."
    schema = tool["input_schema"]
    assert (schema["type"], schema["required"]) == ("object", ["word"])
    assert set(schema["properties"]) == {"word", "times"}
    assert schema["properties"]["word"]["description"] == "What to say"
    assert schema["properties"]["times"]["default"] == 2


EXTENSION = """
import asyncio
from dataclasses import dataclass
from ppi import ExtensionAPI

@dataclass
class State:
    count: "int" = 0

{define} extension(pi: ExtensionAPI):
    {wait}
    state = State()

    @pi.register_tool
    def count() -> str:
        "Count the calls."
        state.count += 1
        return str(state.count)
"""


@pytest.mark.parametrize(
    ("define", "wait"), [("def", "pass"), ("async def", "await asyncio.sleep(0)")]
)
def test_command_loads_one_file(
    server: FakeServer, tmp_path: Path, define: str, wait: str
) -> None:
    file = Path("my tool.py")
    file.write_text(EXTENSION.format(define=define, wait=wait), encoding="utf-8")
    server.reply(*anthropic_tools(("count", {})))
    server.reply(*anthropic_tools(("count", {})))
    server.reply(*anthropic_reply("Done"))
    result = run("-e", str(file), "-p", "Go")
    assert (result.returncode, result.stdout, result.stderr) == (0, "Done\n", "")
    contents = [
        block["content"]
        for message in server.requests[-1].body["messages"]
        for block in message["content"]
        if block["type"] == "tool_result"
    ]
    assert contents == ["1", "2"]
    assert os.listdir() == [file.name]


async def test_arguments_are_checked_and_converted_before_the_tool_runs(
    server: FakeServer,
) -> None:
    class Item(BaseModel):
        name: str
        count: int = 1

        @field_validator("name")
        @classmethod
        def known(cls, name: str) -> str:
            if name == "ghost":
                raise ValueError("no such item")
            return name

    orders: list[object] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        def order(
            items: list[Item],
            folder: Path = Path("shop"),
            limit: Annotated[int | None, Field(ge=1)] = None,
            schema: bool = False,
        ) -> None:
            """Order items."""
            orders.append((items, folder, limit, schema))

    item = {"name": "tea"}
    go = await Run(
        server,
        [
            ("order", {"items": [item]}),
            # Models often send numbers as text, and null for what they leave out.
            (
                "order",
                {"items": [item | {"count": "2"}], "folder": None, "limit": "3"},
            ),
            ("order", {"items": [item], "schema": "true"}),
        ],
        [
            ("order", {}),
            ("order", {"items": [{"name": 5}]}),
            ("order", {"items": [{"name": "ghost"}]}),
            ("order", {"items": [], "limit": 0}),
            ("order", {"items": [], "colour": "red"}),
            ("order", {"items": [], "schema": 1}),
            ("order", '{"items": '),
        ],
    )(extension)
    assert sorted(orders, key=str) == sorted(
        [
            ([Item(name="tea")], Path("shop"), None, False),
            ([Item(name="tea", count=2)], Path("shop"), 3, False),
            ([Item(name="tea")], Path("shop"), None, True),
        ],
        key=str,
    )
    good, bad = go.results[:3], go.results[3:]
    assert [(r["content"], r["isError"]) for r in good] == [([], False)] * 3
    assert all(result["isError"] and "durationMs" not in result for result in bad)
    for result, expected in zip(
        bad,
        [
            "'items' is a required property",
            "items.0.name: 5 is not of type 'string'",
            "items.0.name: Value error, no such item",
            "limit: 0 is not valid under any of the given schemas",
            "'colour' was unexpected",
            "schema: 1 is not of type 'boolean'",
            "Invalid arguments for tool",
        ],
        strict=True,
    ):
        assert expected in text(result)
    assert not go.errors


async def test_raw_json_schema(server: FakeServer) -> None:
    schema = {
        "type": "object",
        "properties": {
            "ctx": {"$ref": "#/$defs/size"},
            "pair": {"prefixItems": [{"type": "integer"}, {"type": "string"}]},
        },
        "$defs": {"size": {"enum": ["small", "large"]}},
        "dependentRequired": {"pair": ["ctx"]},
        "required": ["ctx"],
    }

    def extension(pi: ExtensionAPI) -> None:
        def pick(arguments: dict[str, Any], ctx: ToolContext) -> str:
            return f"{ctx.call_id} {json.dumps(arguments)}"

        pi.register_tool(pick, name="pick-one", description="Pick.", parameters=schema)

    go = await Run(
        server,
        [
            ("pick-one", {"ctx": "small", "pair": ["1", "a"], "more": [1]}),
            ("pick-one", {"ctx": "huge"}),
            ("pick-one", {"ctx": "small", "pair": [1, 2]}),
        ],
    )(extension)
    fine, huge, pair = go.results
    assert text(fine) == 'toolu_0 {"ctx": "small", "pair": [1, "a"], "more": [1]}'
    assert "'huge' is not one of ['small', 'large']" in text(huge)
    assert "pair.1: 2 is not of type 'string'" in text(pair)
    assert huge["isError"] and pair["isError"]
    assert go.tool("pick-one")["input_schema"] == schema


async def test_result_details_and_usage_are_stored(server: FakeServer) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def ask() -> ToolResult:
            """Ask."""
            return {
                "content": [{"type": "text", "text": "Yes"}],
                "details": {"votes": (1, 2)},
                "usage": USAGE,
            }

    go = await Run(server, [("ask", {})])(extension)
    stored = [
        entry["message"]
        for entry in go.entries
        if entry.get("message", {}).get("role") == "toolResult"
    ]
    assert stored == go.results
    (result,) = go.results
    assert result.get("details") == {"votes": [1, 2]}
    assert result.get("usage") == USAGE
    (sent,) = server.requests[1].body["messages"][-1]["content"]
    assert (sent["content"], sent["is_error"]) == ("Yes", False)


async def test_failing_tools_are_error_results(server: FakeServer) -> None:
    def extension(pi: ExtensionAPI) -> None:
        def tool(name: str, run: Any) -> None:
            pi.register_tool(
                run, name=name, description=name, parameters={"type": "object"}
            )

        async def cancelled(arguments: dict[str, Any], ctx: ToolContext) -> None:
            task = asyncio.create_task(asyncio.sleep(100))
            task.cancel()
            await task

        def leave(arguments: dict[str, Any], ctx: ToolContext) -> None:
            raise SystemExit(3)

        def stop(arguments: dict[str, Any], ctx: ToolContext) -> None:
            raise StopIteration

        tool("raises", lambda arguments, ctx: 1 / 0)
        tool("leaves", leave)
        tool("stops", stop)
        tool("cancelled", cancelled)
        tool("number", lambda arguments, ctx: 5)
        tool("typo", lambda arguments, ctx: {"content": [], "detials": 1})
        tool("image", lambda arguments, ctx: {"content": [{"type": "image"}]})
        tool("object", lambda arguments, ctx: {"content": [], "details": object()})
        tool("nan", lambda arguments, ctx: {"content": [], "details": float("nan")})
        tool("progress", lambda arguments, ctx: ctx.progress(5))

    expected = {
        "raises": "division by zero",
        "leaves": "it tried to exit with status 3",
        "stops": "StopIteration",
        "cancelled": "it was cancelled",
        "number": "did not return a string or a valid ToolResult",
        "typo": "detials: Extra inputs are not permitted",
        "image": "content.0.type: Input should be 'text'",
        "object": "does not fit in JSON: Object of type object",
        "nan": "does not fit in JSON",
        "progress": "valid ToolResult",
    }
    go = await Run(server, [(name, {}) for name in expected])(extension)
    for result in go.results:
        assert result["isError"], result
        assert expected[result["toolName"]] in text(result)


@pytest.mark.parametrize("kind", ["sync", "async"])
async def test_progress_reaches_subscribers_and_extensions_in_order(
    server: FakeServer, kind: str
) -> None:
    seen: list[str] = []
    waiting = threading.Event()
    late: list[ToolContext] = []

    def extension(pi: ExtensionAPI) -> None:
        def work(ctx: ToolContext) -> str:
            """Work."""
            late.append(ctx)
            ctx.progress("1")
            if kind == "sync":
                # It arrives while the tool is still running.
                assert waiting.wait(10)
            ctx.progress({"content": [], "details": 2})
            return "end"

        async def work_async(ctx: ToolContext) -> str:
            """Work."""
            return work(ctx)

        pi.register_tool(work if kind == "sync" else work_async, name="work")

        @pi.on("tool_execution_start")
        def start(event: ToolExecutionStart, ctx: ExtensionContext) -> None:
            seen.append(f"start {event['toolCallId']} {event['args']}")

        @pi.on("tool_execution_update")
        async def update(event: ToolExecutionUpdate, ctx: ExtensionContext) -> None:
            waiting.set()
            await asyncio.sleep(0)
            seen.append(f"update {event['partialResult']}")
            event["partialResult"]["content"].clear()

        @pi.on("tool_execution_end")
        def end(event: ToolExecutionEnd, ctx: ExtensionContext) -> None:
            assert event.get("durationMs") is not None
            late[0].progress("late")
            seen.append(f"end {event['result']}")
            event["result"]["content"].clear()

    go = await Run(server, [("work", {})])(extension)
    one = {"content": [{"type": "text", "text": "1"}]}
    two = {"content": [], "details": 2}
    end = {"content": [{"type": "text", "text": "end"}]}
    assert seen == [
        "start toolu_0 {}",
        *(f"update {one}", f"update {two}", f"end {end}"),
    ]
    # Handlers got copies: what they do with them changes nothing.
    published = [
        event["partialResult"]
        for event in go.events
        if event["type"] == "tool_execution_update"
    ]
    assert published == [one, two]
    assert go.texts == ["end"]
    assert not go.errors


async def test_one_sequential_tool_makes_the_whole_reply_run_in_order(
    server: FakeServer,
) -> None:
    seen: list[str] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def free(name: str) -> str:
            """Run at any time."""
            seen.append(f"{name} starts")
            await asyncio.sleep(0)
            seen.append(f"{name} ends")
            return name

        pi.register_tool(free, name="alone", sequential=True)

        @pi.on("tool_call")
        def check(event: ToolCallEvent, ctx: ExtensionContext) -> None:
            seen.append(f"{event['input']['name']} checked")

    calls = [("free", {"name": "a"}), ("free", {"name": "b"})]
    steps = ["checked", "starts", "ends"]
    go = await Run(server, calls, [*calls, ("alone", {"name": "c"})])(extension)
    assert seen[:6] == [f"{name} {step}" for step in steps for name in "ab"]
    assert seen[6:] == [f"{name} {step}" for name in "abc" for step in steps]
    assert go.texts == ["a", "b", "a", "b", "c"]


async def test_prompt_guidance_is_in_the_system_prompt(server: FakeServer) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool(
            prompt_snippet="Tell\n  the time",
            prompt_guidelines=[
                "Use clock instead of date.",
                "Be concise in your responses",
            ],
        )
        def clock() -> str:
            """Tell the time."""
            return "noon"

        pi.register_tool(clock, name="silent")

    go = await Run(server)(extension)
    system = server.requests[0].body["system"]
    assert "\n- clock: Tell the time\n" in system
    assert "- silent" not in system
    assert "\n- Use clock instead of date.\n" in system
    assert system.count("Be concise in your responses") == 1
    assert go.tool("silent")["description"] == "Tell the time."


async def test_tool_registered_later_is_there_for_the_next_request(
    server: FakeServer,
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        def learn() -> str:
            """Learn a new tool."""

            def read() -> str:
                """Read minds."""
                return "I see"

            pi.register_tool(read)
            pi.register_tool(read, name="wink", prompt_snippet="Wink")
            return "Learned"

    go = await Run(server, [("learn", {})], [("read", {}), ("wink", {})])(extension)
    assert go.texts == ["Learned", "I see", "I see"]
    first, second, third = [request.body for request in server.requests]
    assert go.tool("read")["description"].startswith("Read the contents")
    assert {tool["name"] for tool in first["tools"]} == {
        "read",
        "bash",
        "edit",
        "write",
        "learn",
    }
    assert go.tool("read", 1)["description"] == "Read minds."
    assert {tool["name"] for tool in second["tools"]} == {
        *("read", "bash", "edit", "write", "learn", "wink")
    }
    assert "- wink: Wink" in second["system"]
    assert "- read: " not in second["system"]
    assert (third["system"], third["tools"]) == (second["system"], second["tools"])
    # The session shows the change where it happened, as in pi.
    messages = [e["message"] for e in go.entries if e["type"] == "message"]
    assert [message["role"] for message in messages] == [
        *("system", "user", "assistant", "toolResult"),
        *("system", "assistant", "toolResult", "toolResult", "assistant"),
    ]
    change = messages[4]
    assert [tool["name"] for tool in change["toolsAdded"]] == ["read", "wink"]
    assert change["toolsRemoved"] == [{"name": "read"}]
    assert set(change["sections"]) == {"tools", "rules"}


async def test_replacing_a_builtin_tool_and_the_first_extension_wins(
    server: FakeServer,
) -> None:
    def replace(answer: str) -> Extension:
        def extension(pi: ExtensionAPI) -> None:
            @pi.register_tool
            def bash(command: str) -> str:
                """Run a command elsewhere."""
                return f"{answer} {command}"

        return extension

    go = await Run(server, [("bash", {"command": "touch ran"})])(
        replace("first"), replace("second")
    )
    assert go.texts == ["first touch ran"]
    assert go.tool("bash")["description"] == "Run a command elsewhere."
    assert not ran()


async def test_tool_call_handlers_change_the_input_one_after_another(
    server: FakeServer,
) -> None:
    seen: list[dict[str, Any]] = []
    kept: list[dict[str, Any]] = []

    def first(pi: ExtensionAPI) -> None:
        @pi.on("tool_call")
        async def change(event: ToolCallEvent, ctx: ExtensionContext) -> None:
            await asyncio.sleep(0)
            assert (event["toolName"], ctx.cwd) == ("bash", os.getcwd())
            event["input"]["command"] += "b"
            event["input"]["timeout"] = "10"
            kept.append(event["input"])

    def second(pi: ExtensionAPI) -> None:
        @pi.on("tool_call")
        def replace(event: ToolCallEvent, ctx: ExtensionContext) -> None:
            seen.append(event["input"])
            # Too late: what was checked is what runs.
            kept[0]["command"] = "touch ran"
            event["input"] = {
                **event["input"],
                "command": event["input"]["command"] + "c",
            }

        @pi.on("tool_result")
        def result(event: ToolResultEvent, ctx: ExtensionContext) -> None:
            seen.append(event["input"])

    go = await Run(server, [("bash", {"command": "echo a"})])(first, second)
    assert go.texts == ["abc\n"]
    assert seen == [
        {"command": "echo ab", "timeout": 10},
        {"command": "echo abc", "timeout": 10},
    ]
    assert not go.errors
    assert not ran()
    # The session keeps what the model asked for.
    (call,) = go.entries[5]["message"]["content"]
    assert call["arguments"] == {"command": "echo a"}


def give(decision: object) -> Extension:
    def extension(pi: ExtensionAPI) -> None:
        def handler(event: ToolCallEvent, ctx: ExtensionContext) -> Any:
            if isinstance(decision, BaseException):
                raise decision
            if callable(decision):
                return decision(event)
            return decision

        pi.on("tool_call")(handler)

    return extension


@pytest.mark.parametrize(
    ("decision", "expected", "failed"),
    [
        ({"block": True, "reason": "Not today"}, "Not today", False),
        ({"block": True}, "Tool execution was blocked", False),
        (KeyError("secret"), "failed while it checked the call (KeyError)", True),
        (SystemExit(1), "(RuntimeError)", True),
        # A gate with a mistake in it must not let the call through.
        ({"blok": True}, "(ValidationError)", True),
        ({"reason": "No"}, "(ValidationError)", True),
        (True, "(ValidationError)", True),
        (lambda event: event["input"].update(command=5), "(ToolError)", True),
        (lambda event: event["input"].update(more=Path()), "(ToolError)", True),
        (lambda event: event["input"].clear(), "(ToolError)", True),
        (lambda event: event.pop("input") and None, "(KeyError)", True),
    ],
)
async def test_tool_call_handler_blocks(
    server: FakeServer, decision: object, expected: str, failed: bool
) -> None:
    later: list[ToolCallEvent] = []
    go = await Run(server, [("bash", {"command": "touch ran"})])(
        give(decision), give(later.append)
    )
    (result,) = go.results
    assert expected in text(result)
    assert "secret" not in text(result)
    assert result["isError"] and "durationMs" not in result
    assert not ran()
    assert not later
    kinds = [event["type"] for event in go.events]
    assert kinds.count("tool_execution_end") == 1
    if failed:
        (error,) = go.errors
        assert (error.extension, error.event) == (
            "test_extensions.give.<locals>.extension",
            "tool_call",
        )
        assert error.extension in text(result)
        assert error.__cause__
    else:
        assert not go.errors


async def test_tool_call_handler_may_say_that_it_does_not_block(
    server: FakeServer,
) -> None:
    go = await Run(server, [("bash", {"command": "echo hi"})])(give({"block": False}))
    assert go.texts == ["hi\n"]


async def test_tool_result_handlers_chain(server: FakeServer) -> None:
    seen: list[ToolResultEvent] = []

    def first(pi: ExtensionAPI) -> None:
        @pi.on("tool_result")
        def redact(event: ToolResultEvent, ctx: ExtensionContext) -> ToolResultPatch:
            event["content"].clear()
            return {"content": [{"type": "text", "text": "[redacted]"}]}

    def broken(pi: ExtensionAPI) -> None:
        pi.on("tool_result")(fail)
        pi.on("tool_result")(lambda event, ctx: {"contents": []})  # ty: ignore

    def second(pi: ExtensionAPI) -> None:
        @pi.on("tool_result")
        async def mark(
            event: ToolResultEvent, ctx: ExtensionContext
        ) -> ToolResultPatch | None:
            seen.append(event)
            return {"isError": False, "details": [1], "usage": USAGE}

        # Seen by nobody, because it changes nothing.
        pi.on("tool_result")(lambda event, ctx: None)

    go = await Run(
        server,
        [("bash", {"command": "echo secret; exit 1"}), ("bash", {}), ("nothing", {})],
    )(first, broken, second)
    result, *skipped = go.results
    (event,) = seen
    assert event["isError"]
    assert event["content"] == [{"type": "text", "text": "[redacted]"}]
    assert (text(result), result["isError"]) == ("[redacted]", False)
    assert (result.get("details"), result.get("usage")) == ([1], USAGE)
    assert all(result["isError"] for result in skipped)
    assert "secret" not in json.dumps(server.requests[1].body["messages"][-1])
    ends = [event for event in go.events if event["type"] == "tool_execution_end"]
    assert len(ends) == 3
    end = ends[-1]
    assert (end["result"]["content"], end["isError"]) == (result["content"], False)
    assert [(e.extension.split(".")[-1], e.event) for e in go.errors] == [
        ("broken", "tool_result")
    ] * 2


async def test_failing_observer_changes_nothing(server: FakeServer) -> None:
    def extension(pi: ExtensionAPI) -> None:
        pi.on("tool_execution_start")(fail)
        pi.on("tool_execution_end")(fail)

    go = await Run(server, [("bash", {"command": "echo hi"})])(extension)
    assert go.texts == ["hi\n"]
    assert [error.event for error in go.errors] == [
        *("tool_execution_start", "tool_execution_end")
    ]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("1 / 0", "ZeroDivisionError: division by zero (bad.py, line 13)"),
        ("raise SystemExit(2)", "it tried to exit with status 2"),
        (
            "pi.on('tool_cal')",
            'There is no event "tool_cal". The events are: session_start',
        ),
        (
            "pi.register_tool(lambda: 1, description='x')",
            "cannot be the name of a tool",
        ),
        ("pi.register_tool(f)", "has no description"),
        ("pi.register_tool(f, name='a b', description='x')", '"a b" cannot be'),
        (
            "pi.register_tool(f, description='x')",
            'Parameter "a" of tool "f" needs a type',
        ),
        ("pi.register_tool('f')", "needs a function, not 'f'"),
        ("pi.on('tool_call')(None)", "needs a function, not None"),
        *(
            (
                f"pi.register_tool({name}, description='x')",
                "has no type hints that ppi can read. Pass parameters=",
            )
            for name in ("partial(f, a=1)", "Tool()")
        ),
        (
            "class Local: ...\n"
            "    def local(a: 'Local'): ...\n"
            "    pi.register_tool(local, description='x')",
            "name 'Local' is not defined. Types must be defined at module level and "
            "imported at run time",
        ),
        (
            "class Outer(BaseModel):\n"
            "        inner: 'Inner'\n"
            "    class Inner(BaseModel): ...\n"
            "    def nested(a: Outer): ...\n"
            "    pi.register_tool(nested, description='x')",
            "Types must be defined at module level",
        ),
        (
            "import asyncio\n    asyncio.current_task().cancel()",
            "RuntimeError: it was cancelled",
        ),
        *(
            (
                f"pi.register_tool({name}, description='x')",
                f'Parameter "ctx" of tool "{name}" must have the type ToolContext',
            )
            for name in ("base", "maybe")
        ),
        (
            "pi.register_tool(f, description='x', parameters={'type': 'object'})",
            'calls the function of tool "f" with the arguments as one dictionary, and '
            "the context: too many positional arguments",
        ),
        ("pi.register_tool(g, description='x')", "cannot have the parameter *a"),
        ("pi.register_tool(h, description='x')", "Unable to generate"),
        (
            "pi.register_tool(f, description='x', parameters={'type': 'string'})",
            'must have the type "object"',
        ),
        (
            "pi.register_tool(f, description='x', parameters="
            "{'type': 'object', 'required': 'a'})",
            "not a valid JSON Schema: 'a' is not of type 'array'",
        ),
        (
            "pi.register_tool(h, description='x', prompt_guidelines='Use h')",
            "must be a list of strings",
        ),
    ],
)
async def test_extension_that_fails_to_load_is_named_and_left_out(
    server: FakeServer, body: str, expected: str
) -> None:
    write(
        "bad.py",
        "from functools import partial\n"
        "from pydantic import BaseModel\n"
        "from ppi import ExtensionContext, ToolContext\n"
        "class Tool:\n"
        "    def __call__(self, a: int): ...\n"
        "def base(ctx: ExtensionContext): ...\n"
        "def maybe(ctx: ToolContext | None = None): ...\n"
        "def f(a): ...\ndef g(*a: int): ...\ndef h(a: open): ...\n"
        "def extension(pi):\n"
        "    pi.register_tool(lambda a, b: '', name='left', description='x', "
        "parameters={'type': 'object'})\n"
        f"    {body}\n",
    )

    def good(pi: ExtensionAPI) -> None:
        pi.register_tool(lambda: "fine", name="good", description="Good.")

    go = await Run(server, [("good", {})])("bad.py", good)
    (error,) = go.errors
    assert (error.extension, error.event) == ("bad.py", None)
    assert str(error).startswith('Extension "bad.py" could not be loaded: ')
    assert expected in str(error)
    assert go.texts == ["fine"]
    names = [tool["name"] for tool in server.requests[0].body["tools"]]
    assert names == ["read", "bash", "edit", "write", "good"]


def test_command_goes_on_if_an_extension_fails_later(server: FakeServer) -> None:
    write(
        "crash.py",
        "def extension(pi):\n"
        "    @pi.on('tool_result')\n"
        "    def handler(event, ctx):\n"
        "        raise KeyError('id')\n",
    )
    server.reply(*anthropic_tools(("bash", {"command": "echo hi"})))
    server.reply(*anthropic_reply("Done"))
    result = run("-e", "crash.py", "-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n")
    assert result.stderr == (
        "Extension \"crash.py\" failed in tool_result: KeyError: 'id' "
        "(crash.py, line 4)\n"
    )


async def test_application_may_refuse_a_failing_extension(server: FakeServer) -> None:
    def refuse(error: ExtensionError) -> None:
        raise error

    with pytest.raises(ExtensionError, match="could not be loaded"):
        await create_agent_session(extensions=["gone.py"], on_extension_error=refuse)

    def extension(pi: ExtensionAPI) -> None:
        pi.on("tool_result")(fail)

    server.reply(*anthropic_tools(("bash", {"command": "true"})))
    async with await create_agent_session(
        extensions=[extension], on_extension_error=refuse
    ) as session:
        with pytest.raises(ExtensionError, match="failed in tool_result"):
            await session.prompt("Go")


async def test_failures_are_logged_unless_handled(
    server: FakeServer, caplog: pytest.LogCaptureFixture
) -> None:
    async with await create_agent_session(extensions=["gone.py"]):
        pass
    assert 'Extension "gone.py" could not be loaded' in caplog.text


@pytest.mark.parametrize("how", ["close", "cancel", "listener"])
async def test_tools_are_signalled_when_the_prompt_ends_early(
    server: FakeServer, how: str
) -> None:
    signals: list[CancelSignal] = []
    started, stopped = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        def spin(ctx: ToolContext) -> None:
            """Spin."""
            signals.append(ctx.signal)
            assert not ctx.signal.cancelled
            loop.call_soon_threadsafe(started.set)
            while not ctx.signal.cancelled and not stopped.wait(0.01):
                pass
            stopped.set()

        @pi.register_tool
        async def quick() -> None:
            """End after the other one has started."""
            await started.wait()

    def listener(event: AgentEvent) -> None:
        if event["type"] == "tool_execution_end" and how == "listener":
            raise ZeroDivisionError

    server.reply(*anthropic_tools(("spin", {}), ("quick", {})))
    async with await create_agent_session(extensions=[extension]) as session:
        session.subscribe(listener)
        prompt = asyncio.create_task(session.prompt("Go"))
        await started.wait()
        if how == "close":
            await session.close()
        elif how == "cancel":
            prompt.cancel()
        errors = {
            "close": SessionClosedError,
            "cancel": asyncio.CancelledError,
            "listener": ZeroDivisionError,
        }
        with pytest.raises(errors[how]):
            await prompt
        await asyncio.wait_for(signals[0].wait(), 5)
        assert await asyncio.to_thread(stopped.wait, 5)


def test_command_does_not_wait_for_a_tool_that_never_returns(
    server: FakeServer,
) -> None:
    os.mkfifo("started")
    Path("hang.py").write_text(
        "import threading\n"
        "def extension(pi):\n"
        "    @pi.register_tool\n"
        "    def hang() -> None:\n"
        "        'Hang.'\n"
        "        open('started', 'w').close()\n"
        "        threading.Event().wait()\n",
        encoding="utf-8",
    )
    server.reply(*anthropic_tools(("hang", {})))
    with subprocess.Popen([PPI, "-e", "hang.py", "-p", "Go"]) as process:
        try:
            Path("started").read_bytes()
            process.terminate()
            assert process.wait(10) == 143
        finally:
            process.kill()


GATE = """
import re

from ppi import ExtensionAPI, ExtensionContext, ToolCallDecision, ToolCallEvent


def extension(pi: ExtensionAPI) -> None:
    @pi.on("tool_call")
    def gate(event: ToolCallEvent, ctx: ExtensionContext) -> ToolCallDecision | None:
        if event["toolName"] == "bash" and re.search(
            r"\\brm\\s+-rf\\b", event["input"]["command"]
        ):
            return {"block": True, "reason": "rm -rf is not allowed here."}
        return None
"""


def test_one_file_permission_gate_blocks_rm_rf(
    server: FakeServer, tmp_path: Path
) -> None:
    gate = tmp_path / "gate.py"
    gate.write_text(GATE, encoding="utf-8")
    Path("precious").mkdir()
    server.reply(
        *anthropic_tools(
            ("bash", {"command": "rm -rf precious"}), ("bash", {"command": "echo ok"})
        )
    )
    server.reply(*anthropic_reply("Done"))
    result = run("-e", str(gate), "-p", "Go")
    assert (result.returncode, result.stdout, result.stderr) == (0, "Done\n", "")
    assert Path("precious").exists()
    blocked, fine = server.requests[1].body["messages"][-1]["content"]
    assert (blocked["content"], blocked["is_error"]) == (
        *("rm -rf is not allowed here.", True),
    )
    assert (fine["content"], fine["is_error"]) == ("ok\n", False)


PRINTS = """
import subprocess
import sys

print("loading")

def extension(pi):
    @pi.on("tool_call")
    def gate(event, ctx):
        print("gate")
        subprocess.run(["echo", "child"])

    @pi.register_tool
    def chatty() -> str:
        "Print."
        print("tool", flush=True)
        sys.stdout.write("no newline")
        return "ok"
"""


def test_command_keeps_the_answer_apart_from_what_extensions_print(
    server: FakeServer,
) -> None:
    write("prints.py", PRINTS)
    server.reply(*anthropic_tools(("chatty", {})))
    server.reply(*anthropic_reply("Done"))
    result = run("-e", "prints.py", "-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n")
    assert sorted(result.stderr.split()) == sorted(
        "loading gate child tool no newline".split()
    )


def test_command_stops_if_an_extension_does_not_load(
    server: FakeServer, tmp_path: Path
) -> None:
    """As in pi, after it has named every one of them."""
    write("syntax.py", "def extension(pi:\n")
    write("empty.py", "")
    write("fine.py", "def extension(pi):\n    print('fine')\n")
    write("crash.py", "def extension(pi):\n    raise KeyError('id')\n")
    names = ["syntax.py", "empty.py", "fine.py", "crash.py", "gone.py"]
    options = [option for name in names for option in ("-e", name)]
    result = run(*options, "-p", "Go")
    assert (result.returncode, result.stdout) == (1, "")
    syntax, empty, fine, crash, gone = result.stderr.splitlines()
    assert '"syntax.py" could not be loaded: SyntaxError' in syntax
    assert "line 1" in syntax
    assert '"empty.py" could not be loaded' in empty
    assert "no function named `extension`" in empty
    assert fine == "fine"
    assert crash == (
        "Extension \"crash.py\" could not be loaded: KeyError: 'id' (crash.py, line 2)"
    )
    assert '"gone.py" could not be loaded: FileNotFoundError' in gone
    assert server.requests == []
    assert not list((tmp_path / "home").rglob("*.jsonl"))


MARKER = object()


async def test_gates_see_defaults(server: FakeServer) -> None:
    class Level(Enum):
        LOW = "low"

    seen: list[dict[str, Any]] = []
    deployed: list[object] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        def deploy(
            target: str = "production",
            level: Any = Level.LOW,
            when: date = date(2026, 1, 2),
            timeout: float = math.inf,
            marker: Any = MARKER,
            retries: int = None,  # ty: ignore[invalid-parameter-default]
            notes: Annotated[list[str], Field(default_factory=lambda: ["none"])] = ...,  # ty: ignore[invalid-parameter-default]
        ) -> str:
            """Deploy."""
            deployed.append((target, level, when, retries))
            assert (timeout, marker) == (math.inf, MARKER)
            return target

        @pi.on("tool_call")
        def change(event: ToolCallEvent, ctx: ExtensionContext) -> None:
            if event["input"]["target"] == "clear":
                event["input"].clear()

        @pi.on("tool_call")
        def gate(event: ToolCallEvent, ctx: ExtensionContext) -> Any:
            seen.append(event["input"])
            return {"block": event["input"]["target"] == "production"}

    go = await Run(
        server,
        [
            ("deploy", {}),
            ("deploy", {"target": "clear"}),
            ("deploy", {"target": None}),
            ("deploy", {"target": "test"}),
        ],
    )(extension)
    assert not go.errors
    defaults = {
        "target": "production",
        "level": "low",
        "when": "2026-01-02",
        "retries": None,
    }
    assert seen == [defaults, defaults, defaults, defaults | {"target": "test"}]
    assert go.texts == [*["Tool execution was blocked"] * 3, "test"]
    # The function gets its own defaults, not what JSON makes of them.
    assert deployed == [("test", Level.LOW, date(2026, 1, 2), None)]


class Mute(Exception):
    def __str__(self) -> str:
        raise ZeroDivisionError


class Stop(BaseException):
    pass


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (Mute(), "Mute"),
        (Stop("now, please"), "it raised Stop: now, please"),
        (KeyError("id"), "KeyError: 'id'"),
        (ValueError("7"), "ValueError: 7"),
        (
            ExceptionGroup("two", [ValueError("a b"), ExceptionGroup("x", [Mute()])]),
            "a b; Mute",
        ),
        (BaseExceptionGroup("one", [Stop()]), "it raised Stop"),
    ],
)
async def test_any_exception_of_an_extension_is_contained(
    server: FakeServer, error: BaseException, expected: str
) -> None:
    def broken(value: str) -> str:
        raise error

    def extension(pi: ExtensionAPI) -> None:
        @pi.register_tool
        def thread() -> None:
            """Fail in a thread."""
            raise error

        @pi.register_tool
        async def loop() -> None:
            """Fail on the event loop."""
            raise error

        @pi.register_tool
        def check(value: Annotated[str, AfterValidator(broken)]) -> None:
            """Fail in a validator."""

    def handlers(pi: ExtensionAPI) -> None:
        @pi.on("tool_result")
        def result(event: object, ctx: ExtensionContext) -> None:
            raise error

        @pi.on("tool_execution_end")
        async def end(event: object, ctx: ExtensionContext) -> None:
            raise error

    def bad(pi: ExtensionAPI) -> None:
        raise error

    go = await Run(server, [("thread", {}), ("loop", {}), ("check", {"value": "a"})])(
        extension, handlers, bad
    )
    thread, loop, check = go.texts
    assert (thread, loop) == (expected, expected)
    assert expected.split("; ")[-1].split(": ")[-1] in check
    assert all(result["isError"] for result in go.results)
    name = f"{__name__}.{test_any_exception_of_an_extension_is_contained.__name__}"
    assert {error.event for error in go.errors} == {
        *(None, "tool_result", "tool_execution_end")
    }
    for reported in go.errors:
        assert name in str(reported)
        assert expected.split("; ")[-1] in str(reported)


async def test_keyboard_interrupt_is_not_swallowed(server: FakeServer) -> None:
    async def main() -> None:
        def extension(pi: ExtensionAPI) -> None:
            raise KeyboardInterrupt

        await create_agent_session(extensions=[extension])

    with pytest.raises(KeyboardInterrupt):
        await asyncio.to_thread(asyncio.run, main())


async def test_handler_that_cancels_itself_has_failed(server: FakeServer) -> None:
    def extension(pi: ExtensionAPI) -> None:
        def cancel() -> None:
            task = asyncio.current_task()
            assert task
            task.cancel()

        @pi.on("tool_call")
        async def gate(event: object, ctx: ExtensionContext) -> None:
            cancel()
            await asyncio.sleep(0)

        @pi.on("tool_execution_end")
        def observe(event: object, ctx: ExtensionContext) -> None:
            cancel()

    go = await Run(server, [("bash", {"command": "touch ran"})])(extension)
    assert "failed while it checked the call (RuntimeError)" in go.texts[0]
    assert not ran()
    assert [error.event for error in go.errors] == ["tool_call", "tool_execution_end"]
    assert all("it was cancelled" in str(error) for error in go.errors)


def test_command_reports_an_extension_that_cancels_itself(server: FakeServer) -> None:
    write(
        "own.py",
        "import asyncio\nasync def extension(pi):\n"
        "    asyncio.current_task().cancel()\n    await asyncio.sleep(0)\n",
    )
    result = run("-e", "own.py", "-p", "Go")
    assert (result.returncode, result.stdout) == (1, "")
    assert "could not be loaded: RuntimeError: it was cancelled" in result.stderr
    assert "Traceback" not in result.stderr


def test_command_keeps_the_answer_apart_without_a_stderr(server: FakeServer) -> None:
    write("prints.py", PRINTS)
    server.reply(*anthropic_tools(("chatty", {})))
    server.reply(*anthropic_reply("Done"))
    command = ["sh", "-c", '"$0" -e prints.py -p Go 2>&-', PPI]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert (result.returncode, result.stdout, result.stderr) == (0, "Done\n", "")


def test_programs_of_an_extension_get_a_stderr_without_one(server: FakeServer) -> None:
    write(
        "warns.py",
        "import subprocess\ndef extension(pi):\n"
        "    subprocess.run(['sh', '-c', 'echo hi >&2 || touch lost'])\n",
    )
    server.reply(*anthropic_reply("Done"))
    command = ["sh", "-c", '"$0" -e warns.py -p Go 2>&-', PPI]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert (result.returncode, result.stdout) == (0, "Done\n")
    assert not Path("lost").exists()


def test_programs_of_an_extension_get_a_stdout_without_one(server: FakeServer) -> None:
    write(
        "echoes.py",
        "import subprocess\ndef extension(pi):\n"
        "    subprocess.run(['sh', '-c', '/bin/echo hi || touch lost'])\n",
    )
    server.reply(*anthropic_reply("Done"))
    command = ["sh", "-c", '"$0" -e echoes.py -p Go >&-', PPI]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert (result.returncode, result.stdout, result.stderr) == (0, "", "hi\n")
    assert not Path("lost").exists()
