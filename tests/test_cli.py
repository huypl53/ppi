import os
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
