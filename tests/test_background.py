"""The built-in extension `background`: `bash` with commands that run on, and their end."""

import asyncio
import json
import os
import re
import signal
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply, anthropic_tools
from test_builtin import entries, put, settings, tool_names
from test_cli import PPI, run
from test_extension_events import until
from test_extension_ui import User
from test_interactive import CTRL_C, opened
from test_tools import LINGER, Alive

from ppi import (
    AgentSession,
    ExtensionAPI,
    ToolContext,
    create_agent_session,
    create_bash_tool,
    latest_session,
    load_settings,
)

ON = "builtin:background"
OUTPUT = ("job_output", {"number": 1})
STOP = ("job_stop", {"number": 1})
UNTIL_UP = ("bash", {"command": "until [ -e up ]; do sleep 0.02; done"})
WAIT = "until [ -e go ]; do sleep 0.02; done; "


def job(command: str, **more: Any) -> tuple[str, dict[str, Any]]:
    return "bash", {"command": command, "background": True, **more}


def bash(command: str) -> tuple[str, dict[str, Any]]:
    return "bash", {"command": command}


def script(server: FakeServer, *answers: tuple[str, dict[str, Any]] | str) -> None:
    for number, answer in enumerate(answers):
        if isinstance(answer, str):
            server.reply(*anthropic_reply(answer))
        else:
            server.reply(*anthropic_tools(answer, first_id=number))


def touch(name: str) -> None:
    Path(name).touch()


def about(name: str) -> tuple[int, int]:
    """The size of a file and who may use it."""
    status = Path(name).stat()
    return status.st_size, status.st_mode & 0o777


def told(messages: list[Any]) -> list[str]:
    """What the model was told without having asked."""
    return [m["content"][0]["text"] for m in messages if m.get("customType") == ON]


def results(messages: list[Any]) -> list[str]:
    return [m["content"][0]["text"] for m in messages if m["role"] == "toolResult"]


def saved() -> list[Any]:
    latest = latest_session()
    assert latest
    # In the file, the message of an extension is an entry of its own.
    return [
        {"role": "custom", **line}
        if line["type"] == "custom_message"
        else line["message"]
        for line in entries(latest.path)
        if line["type"] in ("message", "custom_message")
    ]


async def background(**options: Any) -> AgentSession:
    return await create_agent_session(extensions=[ON], **options)


@pytest.fixture
def alive(tmp_path: Path) -> Any:
    follower = Alive(tmp_path / "project")
    yield follower
    follower.kill()


# What the model is told


async def test_the_end_comes_by_itself_after_another_answer(server: FakeServer) -> None:
    script(server, job(f"{WAIT}echo $((40 + 2))"), "Started", "Other", "Saw it")
    async with await background() as session:
        await session.prompt("Go")
        await session.prompt("Something else")
        assert not told(session.messages)
        touch("go")
        await until(lambda: session.last_assistant_text == "Saw it")
        await session.wait_for_idle()
    messages = saved()
    assert [m["role"] for m in messages if m["role"] != "system"] == [
        *("user", "assistant", "toolResult", "assistant"),
        *("user", "assistant", "custom", "assistant"),
    ]
    assert results(messages)[0].startswith("Started background job 1.")
    (message,) = told(messages)
    assert "Background job 1 ended with exit code 0" in message
    assert message.endswith("\n\n42\n")


async def test_the_end_comes_between_two_tool_calls(server: FakeServer) -> None:
    script(server, job("echo $((40 + 2)); exit 3"), bash("sleep 1"), "Saw it")
    async with await background() as session:
        await session.prompt("Go")
        (message,) = told(session.messages)
        assert "failed with exit code 3" in message
        assert "42" in message
        assert len(server.requests) == 3
        assert "exit code 3" in json.dumps(server.requests[-1].body)


async def test_output_so_far_and_the_order_of_both_streams(server: FakeServer) -> None:
    command = f"echo $((1)); echo $((1 + 1)) >&2; echo $((1 + 2)); touch up; {WAIT}"
    script(server, job(command), UNTIL_UP, OUTPUT)
    script(server, "Seen", "Saw the end")
    async with await background() as session:
        await session.prompt("Go")
        output = results(session.messages)[-1]
        assert "Background job 1 is running" in output
        assert output.endswith("\n\n1\n2\n3\n")
        touch("go")
        await until(lambda: session.last_assistant_text == "Saw the end")


async def test_a_job_that_is_stopped_is_told_of_once(
    server: FakeServer, alive: Alive
) -> None:
    script(server, job(f"echo $((40 + 2)); {LINGER} touch up; wait"), UNTIL_UP)
    script(server, STOP, STOP, "Stopped")
    async with await background() as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await asyncio.to_thread(alive.wait_until_gone)
        await prompt
        await asyncio.sleep(0.2)
        await session.wait_for_idle()
        assert len(server.requests) == 5
        _, _, stopped, again = results(session.messages)
        assert "Background job 1 was stopped" in stopped
        assert stopped.endswith("\n\n42\n")
        assert "Background job 1 was stopped" in again
    assert not told(saved())


async def test_a_job_lasts_as_long_as_what_it_started(
    server: FakeServer, alive: Alive
) -> None:
    """Otherwise a server that a command leaves behind would belong to nobody."""
    script(server, job(f"{LINGER} echo up"), OUTPUT, "Started")
    async with await background() as session:
        await session.prompt("Go")
        await asyncio.to_thread(alive.wait_until_up)
        assert "is running" in results(session.messages)[-1]
    await asyncio.to_thread(alive.wait_until_gone)


async def test_what_hides_from_a_job_ends_with_it(
    server: FakeServer, alive: Alive
) -> None:
    hidden = f"(exec 9>&-; exec 3> alive; echo $$ >&3; sleep 100) & {WAIT}"
    script(server, job(hidden), "Started", "Saw it")
    async with await background() as session:
        await session.prompt("Go")
        await asyncio.to_thread(alive.wait_until_up)
        touch("go")
        await asyncio.to_thread(alive.wait_until_gone)
        await until(lambda: session.last_assistant_text == "Saw it")


async def test_a_timeout_and_a_wrong_one(server: FakeServer) -> None:
    script(server, job("echo $((40 + 2)); sleep 100", timeout=0.5))
    script(server, job("echo", timeout=0), "Started", "Saw it")
    async with await background() as session:
        await session.prompt("Go")
        assert "must be more than 0" in results(session.messages)[1]
        await until(lambda: bool(told(session.messages)))
        (message,) = told(session.messages)
        assert "timed out after 0.5 seconds" in message
        assert "42" in message


@pytest.mark.parametrize(
    ("command", "size", "end"),
    [
        ("yes abcdefg | head -n 10000", 80_000, "abcdefg"),
        ("seq 3000", 13_893, "2999\n3000"),
        ("head -c 90000 /dev/zero | tr '\\0' x", 90_000, "xxx"),
    ],
)
async def test_long_output_is_cut_with_the_path_of_all_of_it(
    server: FakeServer, command: str, size: int, end: str
) -> None:
    script(server, job(command), "Started", "Saw it")
    async with await background() as session:
        await session.prompt("Go")
        await until(lambda: bool(told(session.messages)))
        (message,) = told(session.messages)
    shown, _, note = message.rpartition("\n\n[Only the end is shown. Full output: ")
    assert about(note.removesuffix("]")) == (size, 0o600)
    assert shown.endswith(end)
    assert len(shown) < 52_000
    assert shown.count("\n") < 2010


async def test_a_directory_that_is_gone(server: FakeServer) -> None:
    script(server, bash("rmdir ../project"), job("echo"), "Started", "Saw it")
    async with await background() as session:
        await session.prompt("Go")
        await until(lambda: bool(told(session.messages)))
        (message,) = told(session.messages)
        assert "No such file or directory" in message


# The limit


@pytest.mark.parametrize("limit", [None, 1])
async def test_one_too_many_is_refused(server: FakeServer, limit: int | None) -> None:
    if limit:
        put(settings(), {"backgroundJobs": limit})
    count = limit or 4
    server.reply(*anthropic_tools(*[job("sleep 100")] * (count + 1)))
    script(server, STOP, job("echo"), "Done", "Saw it")
    async with await background(settings=load_settings()) as session:
        await session.prompt("Go")
        *started, refused, stopped, another = results(session.messages)
    assert len(started) == count
    assert (
        f'{count} background jobs run already, which is the limit of "back' in refused
    )
    assert "was stopped" in stopped
    assert another.startswith(f"Started background job {count + 1}.")


@pytest.mark.parametrize("value", [0, True, "2"])
def test_a_wrong_limit_is_an_error(server: FakeServer, value: object) -> None:
    put(settings(), {"extensions": [ON], "backgroundJobs": value})
    result = run("-p", "Go")
    assert result.returncode == 1
    assert '"backgroundJobs" in the settings must be a whole number' in result.stderr


async def test_an_unknown_number(server: FakeServer) -> None:
    script(server, OUTPUT, "Oh")
    async with await background() as session:
        await session.prompt("Go")
        assert "There is no background job 1" in results(session.messages)[0]


# What stays as it was


async def test_bash_without_background_is_the_same(server: FakeServer) -> None:
    calls = [
        bash("echo 1; echo 2 >&2; echo 3"),
        bash("exit 3"),
        bash("true"),
        ("bash", {"command": "echo 1; sleep 100", "timeout": 0.3}),
        ("bash", {"command": "echo 1", "background": False}),
    ]
    found = []
    for extensions in ([], [ON]):
        server.reply(*anthropic_tools(*calls))
        script(server, "Done")
        async with await create_agent_session(extensions=extensions) as session:
            await session.prompt("Go")
            found.append(
                [
                    (m["content"], m["isError"])
                    for m in session.messages
                    if m["role"] == "toolResult"
                ]
            )
    assert found[0] == found[1]


async def test_an_interrupt_stops_bash_but_no_job(
    server: FakeServer, alive: Alive
) -> None:
    script(server, job(f"{LINGER} wait"), bash("touch up; sleep 100"), OUTPUT, "Seen")
    async with await background() as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await asyncio.to_thread(alive.wait_until_up)
        await until(Path("up").exists)
        await session.abort()
        await prompt
        assert "Command aborted" in results(session.messages)[-1]
        await session.prompt("And the job?")
        assert "Background job 1 is running" in results(session.messages)[-1]
    await asyncio.to_thread(alive.wait_until_gone)


def test_without_it_the_request_is_the_same(server: FakeServer) -> None:
    script(server, "Hi", "Hi")
    run("-p", "Go")
    run("-e", ON, "-p", "Go")
    before, after = (request.body for request in server.requests)
    (plain,) = [tool for tool in before["tools"] if tool["name"] == "bash"]
    (more,) = [tool for tool in after["tools"] if tool["name"] == "bash"]
    assert "background" not in json.dumps(before)
    assert more["input_schema"]["properties"].pop("background")
    assert more["input_schema"] == plain["input_schema"]
    assert more["description"].startswith(plain["description"])
    assert tool_names(server) == [*tool_names(server, 0), "job_output", "job_stop"]


# Gates and other extensions


async def test_a_gate_for_bash_alone_blocks_it(server: FakeServer) -> None:
    """The one of docs/extensions.md, which looks at the name of the tool."""
    guide = Path(__file__).parent.parent / "docs" / "extensions.md"
    gate = next(
        code
        for code in re.findall(r"```python\n(.*?)```", guide.read_text(), re.DOTALL)
        if '"rm -rf"' in code
    )
    assert 'event["toolName"] == "bash"' in gate
    put("gate.py", gate)
    put("precious/file", "x")
    script(server, job("rm -rf precious"), bash("sleep 0.5"), "Blocked")
    async with await create_agent_session(extensions=["gate.py", ON]) as session:
        await session.prompt("Go")
        blocked = [m for m in session.messages if m["role"] == "toolResult"][0]
        assert blocked["isError"]
        assert not told(session.messages)
    assert about("precious/file")[0] == 1


@pytest.mark.parametrize("when", ["loading", "session_start"])
async def test_a_replaced_bash_is_not_passed_by(server: FakeServer, when: str) -> None:
    ran = []

    def sandbox(pi: ExtensionAPI) -> None:
        def register(*_: object) -> None:
            pi.register_tool(own, name="bash", description="In a sandbox")

        def own(command: str) -> str:
            ran.append(command)
            return "sandboxed"

        if when == "loading":
            register()
        else:
            pi.on("session_start")(register)

    script(server, job("touch made"), bash("sleep 0.2"), "Done")
    user = User()
    async with await create_agent_session(extensions=[sandbox, ON], ui=user) as session:
        await session.prompt("Go")
        await session.prompt("/jobs")
        assert "sandboxed" in results(session.messages)
    assert "sleep 0.2" in ran
    assert "made" not in os.listdir()
    assert not {"job_output", "job_stop"} & set(tool_names(server))
    assert "background" not in json.dumps(server.requests[0].body["tools"])
    assert "another extension" in user.seen[-1][1]


async def test_a_child_session_has_the_plain_bash(server: FakeServer) -> None:
    def asks(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def delegate(ctx: ToolContext) -> str:
            """Ask another agent"""
            async with await pi.create_child_session() as child:
                await child.prompt("Go")
                return child.last_assistant_text or ""

    script(server, ("delegate", {}), "From the child", "Done")
    async with await create_agent_session(extensions=[asks, ON]) as session:
        await session.prompt("Go")
        assert results(session.messages) == ["From the child"]
    assert "bash" in tool_names(server, 1)
    assert "background" not in json.dumps(server.requests[1].body["tools"])


async def test_an_extension_can_wrap_bash(server: FakeServer) -> None:
    def extension(pi: ExtensionAPI) -> None:
        bash = create_bash_tool()
        bash.parameters["properties"]["note"] = {"type": "string"}

        async def noted(arguments: dict[str, object], ctx: ToolContext) -> object:
            return f"{arguments['note']}: {await bash.execute(arguments, ctx)}"

        pi.register_tool(
            noted,  # ty: ignore[invalid-argument-type]
            name="bash",
            description=bash.description,
            parameters=bash.parameters,
        )

    script(server, ("bash", {"command": "echo $((40 + 2))", "note": "Mine"}), "Done")
    async with await create_agent_session(extensions=[extension]) as session:
        await session.prompt("Go")
        assert results(session.messages) == ["Mine: 42\n"]
    # Each one is a copy.
    assert "note" not in create_bash_tool().parameters["properties"]


# What the user sees


async def test_jobs_and_the_status_line(server: FakeServer) -> None:
    script(
        server, job(f"echo $((40 + 2)); touch up; {WAIT}exit 3"), "Started", "Saw it"
    )
    user = User()
    async with await background(ui=user) as session:
        await session.prompt("/jobs")
        assert user.seen[-1] == ("info", "There are no background jobs.")
        await session.prompt("Go")
        assert user.seen[-1] == ("background", "1 background job")
        await until(Path("up").exists)
        await session.prompt("/jobs")
        shown = user.seen[-1][1]
        assert "Background job 1 is running" in shown
        assert "42" in shown
        touch("go")
        await until(lambda: session.last_assistant_text == "Saw it")
        assert ("background", None) in user.seen
        assert any("failed with exit code 3" in str(seen[1]) for seen in user.seen)
        await session.prompt("/jobs")
        assert "failed with exit code 3" in user.seen[-1][1]


def test_in_the_terminal(server: FakeServer, alive: Alive) -> None:
    script(server, job(f"{LINGER} wait"), bash("sleep 100"))
    with opened("-e", ON) as window:
        window.send("Go")
        window.wait("1 background job")
        window.wait_for(alive.is_up)
        window.wait("sleep 100")
        window.type(CTRL_C)
        window.wait_until_idle()
        window.send("/jobs")
        assert "1 background job" in window.wait("Background job 1 is running")
        window.type("\x04")
        assert window.leave() == 0
        alive.wait_until_gone()
    (message,) = told(saved())
    assert "Background job 1 was stopped, because the session ended" in message


# The end of the session


def test_print_mode_says_what_it_stopped(server: FakeServer, alive: Alive) -> None:
    script(server, job(f"{LINGER} touch up; wait"))
    script(server, UNTIL_UP, "Bye")
    result = run("-e", ON, "-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Bye\n")
    assert "Background job 1 was stopped, because the session ended" in result.stderr
    alive.wait_until_gone()
    assert len(told(saved())) == 1


def test_sigterm_leaves_nothing_behind(server: FakeServer, alive: Alive) -> None:
    script(server, job(f"{LINGER} wait"))
    server.reply(*anthropic_reply("Wait", Barrier()))
    with subprocess.Popen(
        [PPI, "-e", ON, "-p", "Go"], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as process:
        alive.wait_until_up()
        process.send_signal(signal.SIGTERM)
        _, errors = process.communicate(timeout=20)
    assert process.returncode == 128 + signal.SIGTERM
    alive.wait_until_gone()
    assert b"Background job 1 was stopped" in errors
    assert len(told(saved())) == 1


async def test_an_end_that_nobody_has_read_yet_is_saved(server: FakeServer) -> None:
    script(server, job("echo $((40 + 2))"), bash("sleep 0.5; touch up; sleep 100"))
    async with await background() as session:
        prompt = asyncio.create_task(session.prompt("Go"))
        await until(Path("up").exists)
        await session.abort()
        await prompt
        assert not told(session.messages)
    (message,) = told(saved())
    assert "ended with exit code 0" in message
    assert "42" in message


async def test_a_reload_stops_the_jobs_and_says_so(
    server: FakeServer, alive: Alive
) -> None:
    script(server, job(f"{LINGER} wait"), "Started")
    async with await background() as session:
        await session.prompt("Go")
        await asyncio.to_thread(alive.wait_until_up)
        await session.reload()
        await asyncio.to_thread(alive.wait_until_gone)
        assert (
            "was stopped, because the session was reloaded" in told(session.messages)[0]
        )
