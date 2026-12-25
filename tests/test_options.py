"""JSON mode, and the options for tools, thinking and the system prompt."""

import json
import os
import signal
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fake_server import (
    MESSAGE_START,
    Barrier,
    FakeServer,
    anthropic_block,
    anthropic_reply,
    anthropic_stop,
    anthropic_text,
    anthropic_tools,
    openai_chunk,
    openai_reply,
    openai_tools,
    responses_message,
    responses_reply,
)
from test_abort import started
from test_cli import PPI, run
from test_sessions import read

from ppi import (
    AgentEvent,
    ExtensionAPI,
    ExtensionError,
    PpiError,
    create_agent_session,
)

HAIKU = "anthropic/claude-haiku-5-5"
OPUS = "anthropic/claude-opus-5-6"


@pytest.fixture
def settings(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    chat = {"baseUrl": f"{server.url}/v1"}
    settings = {
        "providers": {
            "local": chat,
            "remote": {**chat, "api": "openai-responses"},
            "openai": chat,
        }
    }
    path = Path.home() / ".ppi" / "settings.json"
    path.parent.mkdir()
    path.write_text(json.dumps(settings), encoding="utf-8")
    return settings


def parsed(output: str | bytes) -> list[dict[str, Any]]:
    """The lines, each of which must be a JSON object that any parser can read."""

    def refuse(name: str) -> None:
        raise AssertionError(name)

    text = output.decode("ascii") if isinstance(output, bytes) else output
    assert not text or text.endswith("\n")
    lines = [json.loads(line, parse_constant=refuse) for line in text.split("\n")[:-1]]
    assert all(isinstance(line, dict) for line in lines)
    return lines


def saved() -> list[dict[str, Any]]:
    [path] = (Path.home() / ".ppi" / "sessions").rglob("*.jsonl")
    return read(path)


def levels(path: Path | None) -> list[str]:
    assert path
    entries = parsed(path.read_text(encoding="utf-8"))
    return [e["thinkingLevel"] for e in entries if e["type"] == "thinking_level_change"]


# JSON mode


@pytest.mark.parametrize("api", ["anthropic", "local", "remote"])
def test_json_mode_writes_what_happens_in_order(
    server: FakeServer, settings: dict[str, Any], api: str
) -> None:
    if api == "anthropic":
        server.reply(*anthropic_tools(("bash", {"command": "echo hi"})))
        server.reply(*anthropic_reply("Dé", "\u2028ne"))
    elif api == "local":
        call = {
            "index": 0,
            "id": "c",
            "function": {"name": "bash", "arguments": '{"command": "echo hi"}'},
        }
        server.reply(*openai_tools([call]))
        server.reply(*openai_reply("Dé", "\u2028ne"))
    else:
        call = {
            **{"type": "function_call", "id": "fc_1", "call_id": "c", "name": "bash"},
            **{"arguments": '{"command": "echo hi"}', "status": "completed"},
        }
        server.reply(*responses_reply(call))
        server.reply(*responses_reply(responses_message("msg_1", "Dé\u2028ne")))
    model = OPUS if api == "anthropic" else f"{api}/m"
    result = run("--mode", "json", "--model", model, "Go")
    assert result.returncode == 0, result.stderr
    header, *events = parsed(result.stdout)
    first, *entries = saved()
    assert header == first
    assert [event["type"] for event in events] == [
        "agent_start",
        "turn_start",
        *("message_start", "message_end") * 3,
        "tool_execution_start",
        "tool_execution_end",
        *("message_start", "message_end"),
        "turn_end",
        "turn_start",
        "message_start",
        *("message_update",) * 2,
        "message_end",
        "turn_end",
        "agent_end",
        "agent_settled",
    ]
    # They are the very messages that the session holds.
    ended = [e["message"] for e in events if e["type"] == "message_end"]
    assert ended == [e["message"] for e in entries if e["type"] == "message"]
    updates = [e for e in events if e["type"] == "message_update"]
    assert all(e.keys() == {"type", "usage", "assistantMessageEvent"} for e in updates)
    text = "".join(e["assistantMessageEvent"]["delta"] for e in updates)
    assert text == "Dé\u2028ne"


def test_json_mode_keeps_all_else_off_stdout(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extension = tmp_path / "noisy.py"
    extension.write_text(
        """
import os

def extension(pi):
    print("loaded")

    @pi.on("session_start")
    def start(event, ctx):
        os.system("echo from a program")
        pi.send_message({"customType": "early", "content": "\\ud83d", "display": True})

    @pi.on("agent_end")
    def end(event, ctx):
        print("bye")
        raise RuntimeError("Broken")
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    server.reply(*anthropic_reply("Hello"))
    # The model of the settings has no known price, which is a warning.
    args = ("--mode", "json", "--no-session", "--usage", "-e", str(extension))
    result = run(*args, "--model", "anthropic/claude-9", "Go")
    assert result.returncode == 0
    header, early, *events = parsed(result.stdout.encode())
    assert header["type"] == "session"
    assert header["cwd"] == str(Path.cwd())
    assert header.keys() == {"type", "version", "id", "timestamp", "cwd"}
    # It came before the prompt, and even before anyone could subscribe.
    assert early["type"] == "message_start"
    assert early["message"]["content"][0]["text"] == "\ud83d"
    assert events[-1]["type"] == "agent_settled"
    for text in ("loaded", "from a program", "bye", "Broken", "cost", "Tokens"):
        assert text in result.stderr
    assert not (Path.home() / ".ppi" / "sessions").exists()


def test_json_mode_shows_a_run_that_an_extension_starts(
    server: FakeServer, tmp_path: Path
) -> None:
    extension = tmp_path / "eager.py"
    extension.write_text(
        """
def extension(pi):
    @pi.on("session_start")
    def start(event, ctx):
        pi.send_user_message("Early")
""",
        encoding="utf-8",
    )
    server.reply(*anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))
    result = run("--mode", "json", "-e", str(extension), "Go")
    assert result.returncode == 0, result.stderr
    header, *events = parsed(result.stdout)
    first, *entries = saved()
    assert header == first
    ended = [e["message"] for e in events if e["type"] == "message_end"]
    assert ended == [e["message"] for e in entries if e["type"] == "message"]
    said = [m["content"][0]["text"] for m in ended if m["role"] != "system"]
    assert said == ["Early", "One", "Go", "Two"]
    assert [e["type"] for e in events].count("agent_settled") == 2


def test_json_mode_reports_failures_on_stderr(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    half = anthropic_text(0, "Half")
    server.reply(MESSAGE_START, *half, *anthropic_stop("refusal"))
    result = run("--mode", "json", "Go")
    assert result.returncode == 1
    assert result.stderr == "The model refused to complete the request.\n"
    answer = parsed(result.stdout)[-2]["messages"][-1]
    assert (answer["stopReason"], answer["content"][0]["text"]) == ("error", "Half")

    result = run("--mode", "json", "--tools", "reed", "Go")
    assert (result.returncode, result.stdout) == (1, "")
    assert "no tool named 'reed'" in result.stderr

    monkeypatch.delenv("ANTHROPIC_API_KEY")
    result = run("--mode", "json", "Go")
    assert result.returncode == 1
    assert [line["type"] for line in parsed(result.stdout)] == ["session"]
    assert "Set the ANTHROPIC_API_KEY" in result.stderr


def test_json_mode_holds_no_number_that_json_cannot_hold(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    """A count that is not a number counts as not reported (#56), so the answer is
    kept and nothing that JSON cannot hold reaches stdout or the session."""
    usage = {"prompt_tokens": 1, "completion_tokens": float("nan")}
    server.reply(openai_chunk({"content": "Hi"}, "stop", usage=usage))
    result = run("--mode", "json", "--model", "local/m", "Go")
    assert result.returncode == 0
    assert "usage that is not a number" not in result.stderr
    answer = parsed(result.stdout)[-2]["messages"][-1]
    assert (answer["stopReason"], answer["content"][0]["text"]) == ("stop", "Hi")
    assert (answer["usage"]["input"], answer["usage"]["output"]) == (1, 0)
    [entry] = saved()[-1:]
    assert entry["message"]["usage"] == answer["usage"]


def test_json_mode_tells_of_an_interrupt(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hel", Barrier(), "lo"))
    with started(PPI, "--mode", "json", "Go") as process:
        assert process.stdout
        seen = b""
        while b"Hel" not in seen:
            seen += os.read(process.stdout.fileno(), 10_000)
        process.send_signal(signal.SIGINT)
        rest, errors = process.communicate(timeout=10)
    assert (process.returncode, errors) == (-signal.SIGINT, b"")
    *_, end, settled = parsed(seen + rest)
    assert settled["type"] == "agent_settled"
    assert end["messages"][-1]["stopReason"] == "aborted"
    assert end["messages"][-1] == saved()[-1]["message"]


def test_json_mode_ends_quietly_when_the_reader_leaves(server: FakeServer) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    with started(PPI, "--mode", "json", "Go") as process:
        assert process.stdout
        assert process.stderr
        assert parsed(process.stdout.readline())[0]["type"] == "session"
        process.stdout.close()
        barrier.release()
        assert process.stderr.read() == b""
    assert process.returncode == 1


def test_json_mode_shows_a_retry(server: FakeServer) -> None:
    server.reply(MESSAGE_START, *anthropic_text(0, "Half"))
    server.reply(*anthropic_reply("Whole"))
    result = run("--mode", "json", "Go")
    assert result.returncode == 0, result.stderr
    events = parsed(result.stdout)
    shown = ("agent_end", "auto_retry_start", "auto_retry_end", "agent_settled")
    failed, start, end, done, _ = [e for e in events if e["type"] in shown]
    assert (failed["willRetry"], done["willRetry"]) == (True, False)
    assert start["errorMessage"] == failed["messages"][-1]["errorMessage"]
    assert (start["attempt"], start["maxAttempts"], start["delayMs"]) == (1, 3, 2000)
    assert end == {"type": "auto_retry_end", "success": True, "attempt": 1}
    # The session keeps the failed answer, and an edit that hides it from the model.
    half, edit, whole = saved()[-3:]
    assert half["message"] == failed["messages"][-1]
    assert (edit["type"], edit["targetId"]) == ("context_edit", half["id"])
    assert whole["message"] == done["messages"][-1]


@pytest.mark.parametrize("option", [["-p"], ["--mode", "json", "--no-session"]])
def test_failure_to_write_is_explained(server: FakeServer, option: list[str]) -> None:
    server.reply(*anthropic_reply("Hel", "lo"))
    with Path(os.devnull).open("rb") as read_only:
        result = subprocess.run(
            [PPI, *option, "Go"],
            check=False,
            stdout=read_only,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
    assert result.stderr == "Could not write to stdout: Bad file descriptor.\n"
    assert result.returncode == 1
    if option == ["-p"]:
        # As with a closed pipe, the prompt has ended there, and can be continued.
        assert saved()[-1]["message"]["role"] == "user"
        server.reply(*anthropic_reply("Two"))
        assert run("-p", "-c", "More").stdout == "Two\n"


@pytest.mark.parametrize(
    ("args", "reason"),
    [
        (["--mode", "json"], "needs a prompt"),
        (["--mode", "xml", "Go"], "invalid choice"),
        (["-p", "--thinking", "hard", "Go"], "invalid choice"),
        (["-p", "--tools", " ,", "Go"], "--no-tools"),
        (["-p", "--tools", "read", "--no-tools", "Go"], "not allowed with"),
    ],
)
def test_options_that_make_no_sense_are_refused(args: list[str], reason: str) -> None:
    result = run(*args)
    assert (result.returncode, result.stdout) == (2, "")
    assert reason in result.stderr


# Tools


def test_command_chooses_the_tools(server: FakeServer) -> None:
    server.reply(*anthropic_tools(("bash", {"command": "touch made"})))
    server.reply(*anthropic_reply("One"))
    assert run("-p", "--tools", "read, edit", "Go").returncode == 0
    first, second = server.requests
    assert [tool["name"] for tool in first.body["tools"]] == ["read", "edit"]
    refusal = second.body["messages"][-1]["content"][0]["content"]
    assert "Tool bash not found. Available tools: read, edit" in str(refusal)
    assert not Path("made").exists()

    server.reply(*anthropic_tools(("bash", {}), first_id=1))
    server.reply(*anthropic_reply("Two"))
    assert run("-p", "-c", "--no-tools", "Go").returncode == 0
    assert not server.requests[-1].body.get("tools")
    refusal = server.requests[-1].body["messages"][-1]["content"][0]["content"]
    assert refusal == "Tool bash not found. Available tools: (none)"


async def test_extension_cannot_exceed_the_tools(server: FakeServer) -> None:
    server.reply(*anthropic_reply("One"))
    seen: list[list[str]] = []

    def extension(pi: ExtensionAPI) -> None:
        pi.register_tool(lambda: "", name="mine", description="Mine.")
        pi.register_tool(lambda: "", name="other", description="Other.")

        @pi.on("session_start")
        def start(event: object, ctx: object) -> None:
            pi.set_active_tools(["read", "bash", "mine", "other"])
            seen.append(pi.get_active_tools())
            pi.register_tool(lambda: "", name="late", description="Late.")

    async with await create_agent_session(
        extensions=[extension], tools=["read", "mine", "late"]
    ) as session:
        await session.prompt("Go")
    assert seen == [["read", "mine"]]
    names = [tool["name"] for tool in server.requests[0].body["tools"]]
    assert names == ["read", "mine", "late"]

    with pytest.raises(PpiError, match=r"no tool named 'late'\. Choose from: read,"):
        await create_agent_session(tools=["read", "late"])
    with pytest.raises(TypeError, match="not one string"):
        await create_agent_session(tools="read")


# System prompt


def test_text_is_added_to_the_system_prompt(server: FakeServer) -> None:
    server.reply(*anthropic_reply("One"))
    extra = ("--append-system-prompt", "Be brief.", "--append-system-prompt", "Rhyme.")
    assert run("-p", *extra, "Go").returncode == 0
    system = server.requests[0].body["system"]
    assert "</rules>\n\n<addendum>\nBe brief.\n\nRhyme.\n</addendum>\n\n<cwd>" in str(
        system
    ).replace("\\n", "\n")
    # Like the tools, it is that of the command and not of the session.
    server.reply(*anthropic_reply("Two"))
    empty = ("--append-system-prompt", "") * 2
    assert run("-p", "-c", *empty, "Go").returncode == 0
    assert "addendum" not in str(server.requests[1].body["system"])


# Thinking


@pytest.mark.parametrize(
    ("model", "level", "sent", "used"),
    [
        (OPUS, None, {"output_config": {"effort": "medium"}}, "medium"),
        (OPUS, "max", {"output_config": {"effort": "max"}}, "max"),
        (OPUS, "off", {"output_config": {"effort": "low"}}, "low"),
        (
            HAIKU,
            "off",
            {"thinking": {"type": "disabled"}, "output_config": None},
            "off",
        ),
        (
            "anthropic/claude-fable-5-1",
            None,
            {
                "thinking": {
                    "type": "adaptive",
                    "display": "summarized",
                    "block_binding": {"prefix_mismatch_behavior": "drop_block"},
                }
            },
            "medium",
        ),
        ("anthropic/new", None, {"thinking": None, "output_config": None}, "off"),
        (
            "anthropic/new",
            "high",
            {
                "thinking": {"type": "adaptive", "display": "summarized"},
                "output_config": {"effort": "high"},
            },
            "high",
        ),
        ("local/m", None, {"reasoning_effort": None}, "off"),
        ("local/m", "off", {"reasoning_effort": None}, "off"),
        ("local/m", "minimal", {"reasoning_effort": "minimal"}, "minimal"),
        ("remote/m", None, {"reasoning": None, "include": None}, "off"),
        (
            "remote/m",
            "xhigh",
            {
                "reasoning": {"effort": "xhigh", "summary": "auto"},
                "include": ["reasoning.encrypted_content"],
            },
            "xhigh",
        ),
        ("openai/gpt-6-luna", "off", {"reasoning": {"effort": "none"}}, "off"),
        (
            "openai/gpt-6.2-sol",
            "minimal",
            {"reasoning": {"effort": "low", "summary": "auto"}},
            "low",
        ),
    ],
)
def test_level_is_sent_and_recorded(
    server: FakeServer,
    settings: dict[str, Any],
    model: str,
    level: str | None,
    sent: dict[str, Any],
    used: str,
) -> None:
    if model.startswith("anthropic"):
        server.reply(*anthropic_reply("One"))
    elif model.startswith("local"):
        server.reply(*openai_reply("One"))
    else:
        server.reply(*responses_reply(responses_message("msg_1", "One")))
    choice = ["--thinking", level] if level else []
    result = run("-p", "--model", model, *choice, "Go")
    assert result.returncode == 0, result.stderr
    body = server.requests[0].body
    assert {name: body.get(name) for name in sent} == sent
    [recorded] = [e for e in saved() if e["type"] == "thinking_level_change"]
    assert recorded["thinkingLevel"] == used
    is_other = bool(level) and level != used
    warning = f"does not have the thinking level {level}, so it gets {used}."
    assert (warning in result.stderr) == is_other


async def test_level_goes_on_with_the_session_and_its_model(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    for _ in range(3):
        server.reply(*anthropic_reply("One"))
    async with await create_agent_session(
        model=HAIKU, settings=settings, thinking_level="off"
    ) as session:
        assert session.thinking_level == "off"
        await session.prompt("Go")
        session.set_model(OPUS)
        assert session.thinking_level == "low"
        await session.prompt("Go")
        # What was asked for is not forgotten.
        session.set_model(HAIKU)
        assert session.thinking_level == "off"
        path = session.session_file
    assert levels(path) == ["off", "low", "off"]
    efforts = [request.body.get("output_config") for request in server.requests]
    assert efforts == [None, {"effort": "low"}]

    async with await create_agent_session(
        settings=settings, session_file=path
    ) as session:
        assert session.thinking_level == "off"
        await session.prompt("Go")
    assert levels(path) == ["off", "low", "off"]
    async with await create_agent_session(
        settings=settings, session_file=path, thinking_level="high"
    ) as session:
        assert session.thinking_level == "high"


async def test_unknown_model_keeps_only_a_level_that_was_chosen(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    for _ in range(4):
        server.reply(*openai_reply("One"))
    options: dict[str, Any] = {"settings": settings, "model": "local/m"}
    async with await create_agent_session(**options, thinking_level="high") as session:
        await session.prompt("Go")
        path = session.session_file
    async with await create_agent_session(**options, session_file=path) as session:
        await session.prompt("Go")
    # Another one may refuse it.
    options["model"] = "local/other"
    async with await create_agent_session(**options, session_file=path) as session:
        await session.prompt("Go")
    sent = [request.body.get("reasoning_effort") for request in server.requests]
    assert sent == ["high", "high", None]
    assert levels(path) == ["high", "off"]


async def test_off_of_an_unknown_model_is_no_choice(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    server.reply(*openai_reply("One"))
    async with await create_agent_session(settings=settings, model="local/m") as it:
        await it.prompt("Go")
        path = it.session_file
    for model, level in ((HAIKU, "medium"), ("local/m", "off"), (OPUS, "medium")):
        async with await create_agent_session(
            settings=settings, session_file=path, model=model
        ) as it:
            assert it.thinking_level == level
            it.set_name("Saved")
    assert levels(path) == ["off", "medium", "off", "medium"]


async def test_level_that_does_not_exist_is_explained() -> None:
    wrong: Any = "hard"
    with pytest.raises(ValueError, match="off, minimal, low.*not 'hard'"):
        await create_agent_session(thinking_level=wrong)


async def test_signed_thinking_survives_other_tools_and_another_prompt(
    server: FakeServer,
) -> None:
    signed = {"type": "thinking", "thinking": "Hm", "signature": "abc"}
    server.reply(
        MESSAGE_START,
        *anthropic_block(
            0,
            {"type": "thinking", "thinking": "", "signature": ""},
            {"type": "thinking_delta", "thinking": "Hm"},
            {"type": "signature_delta", "signature": "abc"},
        ),
        *anthropic_text(1, "One"),
        *anthropic_stop(),
    )
    async with await create_agent_session() as session:
        await session.prompt("Go")
        path = session.session_file
    server.reply(*anthropic_reply("Two"))
    async with await create_agent_session(
        session_file=path, tools=["read"], append_system_prompt="Be brief."
    ) as session:
        await session.prompt("Go")
    request = server.requests[1]
    assert request.body["messages"][1]["content"][0] == signed
    # The API refuses a signature after such a change, unless it is told to drop it.
    binding = request.body["thinking"]["block_binding"]
    assert binding == {"prefix_mismatch_behavior": "drop_block"}
    beta = request.headers["anthropic-beta"]
    assert beta == "thinking-binding-controls-2026-08-01"


async def test_signed_thinking_stays_away_when_it_is_disabled(
    server: FakeServer,
) -> None:
    server.reply(
        MESSAGE_START,
        *anthropic_block(
            0,
            {"type": "thinking", "thinking": "Hm", "signature": ""},
            {"type": "signature_delta", "signature": "abc"},
        ),
        *anthropic_block(1, {"type": "redacted_thinking", "data": "xyz"}),
        *anthropic_text(2, "One"),
        *anthropic_stop(),
    )
    server.reply(*anthropic_reply("Two"))
    server.reply(*anthropic_reply("Three"))
    async with await create_agent_session(model=HAIKU, thinking_level="high") as it:
        await it.prompt("Go")
        path = it.session_file
    async with await create_agent_session(
        session_file=path, thinking_level="off", tools=["read"]
    ) as it:
        await it.prompt("More")
    async with await create_agent_session(
        session_file=path, thinking_level="low"
    ) as it:
        await it.prompt("More")
    _, disabled, on = server.requests
    assert disabled.body["thinking"] == {"type": "disabled"}
    assert disabled.body["messages"][1]["content"] == [{"type": "text", "text": "One"}]
    # It is still in the session, for when the model thinks again.
    kinds = [block["type"] for block in on.body["messages"][1]["content"]]
    assert kinds == ["thinking", "redacted_thinking", "text"]


async def test_reasoning_details_go_back_as_they_were(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    def text(value: object, **more: object) -> dict[str, Any]:
        return {"type": "reasoning.text", "text": value, **more}

    sealed = {"type": "reasoning.encrypted", "data": "xyz", "id": "r", "index": 1}
    call = {
        "index": 0,
        "id": "c",
        "function": {"name": "bash", "arguments": '{"command": "echo hi"}'},
    }
    server.reply(
        openai_chunk(
            {"reasoning": "Let ", "reasoning_details": [text("Let ", index=0)]}
        ),
        openai_chunk(
            {"reasoning": "me", "reasoning_details": [text("me", format="f"), None]}
        ),
        openai_chunk({"reasoning_details": [text(None, signature="s", index=0)]}),
        openai_chunk({"reasoning_details": [sealed]}),
        *openai_tools([call]),
    )
    # Some models show nothing of their thinking.
    server.reply(openai_chunk({"reasoning_details": [sealed]}), *openai_reply("Done"))
    server.reply(*openai_reply("Bye"))
    server.reply(*openai_reply("Other"))
    async with await create_agent_session(
        model="local/m", settings=settings
    ) as session:
        await session.prompt("Go")
        path = session.session_file
    async with await create_agent_session(
        settings=settings, session_file=path
    ) as session:
        await session.prompt("Leave")
        session.set_model("local/other")
        await session.prompt("Leave")
    *_, resumed, other = server.requests
    first, second = [m for m in resumed.body["messages"] if m["role"] == "assistant"]
    merged = {**text("Let me"), "index": 0, "format": "f", "signature": "s"}
    assert first["reasoning_details"] == [merged, sealed]
    assert "reasoning" not in first
    assert second["reasoning_details"] == [sealed]
    for message in other.body["messages"]:
        assert "reasoning_details" not in message, message


async def test_on_event_hears_what_happens_while_the_session_starts(
    server: FakeServer,
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        def start(event: object, ctx: object) -> None:
            pi.send_message({"customType": "x", "content": "Hi", "display": False})

    events: list[AgentEvent] = []
    async with await create_agent_session(
        extensions=[extension], on_event=events.append
    ):
        assert [event["type"] for event in events] == ["message_start", "message_end"]


async def test_failure_of_on_event_is_not_that_of_the_extension(
    server: FakeServer,
) -> None:
    def extension(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        def start(event: object, ctx: object) -> None:
            pi.send_message({"customType": "x", "content": "Hi", "display": False})

    def listener(event: AgentEvent) -> None:
        raise RuntimeError("Broken")

    errors: list[ExtensionError] = []
    with pytest.raises(RuntimeError, match="Broken"):
        await create_agent_session(
            extensions=[extension],
            on_event=listener,
            on_extension_error=errors.append,
        )
    assert not errors
