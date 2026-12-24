import os
import pty
import select
import subprocess
import sysconfig
from importlib.metadata import version
from pathlib import Path

import pytest
from fake_server import (
    Barrier,
    FakeServer,
    anthropic_reply,
    anthropic_tools,
)
from real_pi import run_pi

PPI = Path(sysconfig.get_path("scripts"), "ppi")


def run(*args: str, typed: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [PPI, *args],
        input=typed,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_version() -> None:
    result = run("--version")
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"ppi {version('ppi-agent')}\n"


def test_print_mode_writes_the_answer_and_exits(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hel", "lo"))
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout, result.stderr) == (0, "Hello\n", "")
    assert server.requests[0].body["messages"][0]["content"][0]["text"] == "Hi"


def test_print_mode_streams_to_a_pipe(server: FakeServer) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    with subprocess.Popen([PPI, "-p", "Hi"], stdout=subprocess.PIPE) as process:
        assert process.stdout
        assert os.read(process.stdout.fileno(), 100) == b"Hel"
        barrier.release()
        assert process.stdout.read() == b"lo\n"
    assert process.returncode == 0


def test_print_mode_uses_tools_and_prints_only_what_the_model_says(
    server: FakeServer, tmp_path: Path
) -> None:
    server.reply(*anthropic_tools(("bash", {"command": "echo hi | tee made; exit 1"})))
    server.reply(*anthropic_reply("Done"))
    result = run("-p", "Go")
    assert (result.returncode, result.stdout, result.stderr) == (0, "Done\n", "")
    assert (tmp_path / "project" / "made").read_text(encoding="utf-8") == "hi\n"


def test_missing_key_is_explained_on_stderr(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert "Set the ANTHROPIC_API_KEY" in result.stderr
    assert "Traceback" not in result.stderr
    assert server.requests == []


def test_provider_failure_goes_to_stderr(server: FakeServer) -> None:
    server.reply("No\x1b[2J", status=401)
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert result.stderr == (
        "Anthropic error 401: No?[2J. Check the key in ANTHROPIC_API_KEY, and what it "
        "may be used for.\n"
    )


def test_truncated_answer_fails(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Half", stop_reason="max_tokens"))
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "Half\n")
    assert "truncated" in result.stderr


def test_closed_pipe_ends_quietly(server: FakeServer) -> None:
    barrier = Barrier()
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    with subprocess.Popen(
        [PPI, "-p", "Hi"], stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as process:
        assert process.stdout
        assert process.stderr
        os.read(process.stdout.fileno(), 100)
        process.stdout.close()
        barrier.release()
        assert process.stderr.read() == b""
    assert process.returncode == 1


@pytest.mark.parametrize("args", [["-p"], ["-p", ""], ["Hi"]])
def test_prompt_and_print_flag_need_each_other(args: list[str]) -> None:
    result = run(*args)
    assert (result.returncode, result.stdout) == (2, "")


@pytest.mark.parametrize(
    "piped", ["A diff\n", " \n one\r\ntwo\t \n", "\ufeffmarked", " \n", ""]
)
@pytest.mark.parametrize("prompt", [["Review"], [""], []])
def test_piped_input_is_added_as_in_pi(
    server: FakeServer,
    pi: tuple[Path, Path],
    tmp_path: Path,
    piped: str,
    prompt: list[str],
) -> None:
    if not piped.strip() and not any(prompt):
        result = run("-p", *prompt, typed=piped)
        assert (result.returncode, result.stdout) == (2, "")
        assert "-p needs a prompt, as an argument or piped to ppi" in result.stderr
        return
    for _ in range(2):
        server.reply(*anthropic_reply("Fine"))
    result = run("-p", *prompt, typed=piped)
    assert (result.returncode, result.stdout, result.stderr) == (0, "Fine\n", "")
    project = tmp_path / "project"
    run_pi(*pi, project, server, "--no-session", "-p", *prompt, piped=piped)
    ours, theirs = (
        request.body["messages"][0]["content"][0]["text"] for request in server.requests
    )
    assert ours == theirs


@pytest.mark.parametrize("option", [["-r"], ["--fork", "x"]])
def test_piped_input_is_no_prompt_where_the_choice_is_read(option: list[str]) -> None:
    result = run(*option, "-p", typed="1\nrest")
    assert (result.returncode, result.stdout) == (2, "")
    assert "as an argument, because stdin is for your choice" in result.stderr
    assert "piped" not in result.stderr.splitlines()[-1]


def test_piped_input_in_json_mode_and_not_in_utf_8(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Fine"))
    command = [PPI, "--mode", "json", "Look"]
    done = subprocess.run(command, input=b"\xff\n", capture_output=True, check=False)
    assert (done.returncode, done.stderr) == (0, b"")
    assert server.requests[0].body["messages"][0]["content"][0]["text"] == "\ufffdLook"


COMMAND = """
def extension(pi):
    @pi.register_command("danger")
    def danger(args, ctx):
        ctx.ui.notify(f"ran {args}")
"""


def test_piped_input_runs_a_command_only_if_it_is_the_whole_prompt(
    server: FakeServer,
) -> None:
    Path("commands.py").write_text(COMMAND, encoding="utf-8")
    server.reply(*anthropic_reply("Fine"))
    result = run("-e", "commands.py", "-p", "Explain", typed="/danger x")
    assert (result.returncode, result.stdout, result.stderr) == (0, "Fine\n", "")
    sent = server.requests[0].body["messages"][0]["content"][0]["text"]
    assert sent == "\n/danger xExplain"
    result = run("-e", "commands.py", "-p", typed="/danger x")
    assert (result.returncode, result.stdout, result.stderr) == (0, "", "ran x\n")


@pytest.mark.parametrize("stdin", ["closed", "null", "nohup"])
def test_print_mode_works_without_an_input(server: FakeServer, stdin: str) -> None:
    server.reply(*anthropic_reply("Fine"))
    source = {"closed": "<&-", "null": "< /dev/null", "nohup": "0> /dev/null"}[stdin]
    command = f'"$0" -p Hi {source}'
    done = subprocess.run(
        ["sh", "-c", command, PPI], capture_output=True, check=False, text=True
    )
    assert (done.returncode, done.stdout, done.stderr) == (0, "Fine\n", "")


def test_input_that_does_not_end_is_explained(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Fine"))
    with subprocess.Popen(
        [PPI, "-p", "Hi"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as process:
        assert process.stdin and process.stderr and process.stdout
        assert b"Waiting for the end of the input" in process.stderr.readline()
        assert server.requests == []
        process.stdin.write(b"Late ")
        process.stdin.close()
        assert process.stdout.read() == b"Fine\n"
    assert server.requests[0].body["messages"][0]["content"][0]["text"] == "LateHi"


def test_input_that_is_too_large_is_refused(server: FakeServer, tmp_path: Path) -> None:
    result = run("-p", "Hi", typed="x" * 10_000_001)
    assert (result.returncode, result.stdout) == (1, "")
    assert "The piped input is larger than 10 MB. Save it in a file" in result.stderr
    assert server.requests == []
    assert not list((tmp_path / "home").rglob("*.jsonl"))


NOTIFIES = """
def extension(pi):
    @pi.on("agent_start")
    def start(event, ctx):
        ctx.ui.notify("Chatter")
        ctx.ui.notify("Careful", "warning")

    @pi.register_command("report")
    async def report(args, ctx):
        ctx.ui.notify(f"\\x1b[2JAll good: {ctx.has_ui}, {await ctx.ui.confirm('Sure?')}")
"""


@pytest.mark.parametrize("mode", [["-p"], ["--mode", "json"]])
def test_what_a_command_reports_goes_to_stderr(
    server: FakeServer, mode: list[str]
) -> None:
    Path("notifies.py").write_text(NOTIFIES, encoding="utf-8")
    result = run("-e", "notifies.py", *mode, "/report")
    assert (result.returncode, result.stderr) == (0, "?[2JAll good: False, None\n")
    assert "All good" not in result.stdout
    server.reply(*anthropic_reply("Fine"))
    result = run("-e", "notifies.py", *mode, "Hi")
    assert (result.returncode, result.stderr) == (0, "Careful\n")


DELEGATES = """
def extension(pi):
    @pi.register_command("report")
    def report(args, ctx):
        ctx.ui.notify("Child is done")

    @pi.register_command("delegate")
    async def delegate(args, ctx):
        async with await pi.create_child_session(ui=ctx.ui) as child:
            await child.prompt("/report")
"""


def test_what_a_command_of_a_child_reports_goes_to_stderr(server: FakeServer) -> None:
    Path("delegates.py").write_text(DELEGATES, encoding="utf-8")
    result = run("-e", "delegates.py", "-p", "/delegate")
    assert (result.returncode, result.stderr) == (0, "Child is done\n")


PARTS = ("a\x1b", "[31", "mred\x1b[2J\x1b]0;t\x07 b\r", "\nc\x1b[")


def test_answer_cannot_control_the_terminal(server: FakeServer) -> None:
    server.reply(*anthropic_reply(*PARTS))
    end, tty = pty.openpty()
    try:
        done = subprocess.run([PPI, "-p", "Hi"], stdout=tty, stdin=tty, check=False)
        shown = b""
        while not shown.endswith(b"\n") or select.select([end], [], [], 0)[0]:
            shown += os.read(end, 1000)
    finally:
        os.close(tty)
        os.close(end)
    assert done.returncode == 0
    assert shown == b"ared?[2J?]0;t? b\r\nc?[\r\n"


def test_answer_in_a_pipe_stays_as_it_is(server: FakeServer) -> None:
    server.reply(*anthropic_reply(*PARTS))
    done = subprocess.run(
        [PPI, "-p", "Hi"], capture_output=True, stdin=subprocess.DEVNULL, check=False
    )
    assert done.stdout.decode() == "".join(PARTS) + "\n"
