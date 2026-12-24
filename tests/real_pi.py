"""Runs the real pi 1.11.0 against the fake server, never against a real provider.

`uv run python tests/real_pi.py` installs it from npm in a temporary directory and
generates the files in `tests/fixtures/pi-1.11.0/` again. No test needs that.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

from fake_server import (
    MESSAGE_START,
    FakeServer,
    anthropic_block,
    anthropic_reply,
    anthropic_stop,
)

VERSION = "1.11.0"
FIXTURES = Path(__file__).parent / "fixtures" / f"pi-{VERSION}"


def run_pi(
    pi: str | Path, home: Path, project: Path, server: FakeServer, *args: str
) -> str:
    """Run pi with a temporary home, and check that it only talked to the server."""
    agent = home / "pi-agent"
    agent.mkdir(exist_ok=True)
    (agent / "models.json").write_text(
        json.dumps({"providers": {"anthropic": {"baseUrl": server.url}}}),
        encoding="utf-8",
    )
    before = len(server.requests)
    result = subprocess.run(
        [pi, *args],
        cwd=project,
        # Nothing is inherited, so that no real key or setting can reach pi. Any other
        # address would go through the proxy, which records the attempt and refuses.
        env={
            "PATH": os.environ["PATH"],
            "HOME": str(home),
            "PI_CODING_AGENT_DIR": str(agent),
            "PI_OFFLINE": "1",
            "ANTHROPIC_API_KEY": "dummy-key",
            "HTTP_PROXY": server.url,
            "HTTPS_PROXY": server.url,
            "NO_PROXY": "127.0.0.1",
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        encoding="utf-8",
        timeout=60,
    )
    assert (result.returncode, result.stderr) == (0, ""), result
    for request in server.requests[before:]:
        assert request.path == "/v1/messages?beta=true"
        assert request.headers["x-api-key"] == "dummy-key"
    return result.stdout


def generate() -> None:
    # A fixed place outside the home, because pi stores these paths in its sessions.
    root = Path("/tmp/ppi-fixtures").resolve()
    root.mkdir(mode=0o700)
    server = FakeServer()
    try:
        home, project = root / "home", root / "project"
        home.mkdir()
        project.mkdir()
        (project / "notes.txt").write_text("Buy milk\n", encoding="utf-8")
        package = f"@earendil-works/pi-coding-agent@{VERSION}"
        subprocess.run(
            ["npm", "install", "--ignore-scripts", "--no-audit", "--no-fund", package],
            cwd=root,
            env={"PATH": os.environ["PATH"], "HOME": str(home)},
            check=True,
        )
        pi = root / "node_modules" / ".bin" / "pi"

        def record(name: str, *args: str) -> None:
            sessions = root / name
            for prompt in ("Hi", "More"):
                run_pi(
                    *(pi, home, project, server, "--session-dir", str(sessions)),
                    *("--model", "claude-opus-5-6", "--continue", *args, "-p", prompt),
                )
            (session,) = sessions.glob("*.jsonl")
            text = session.read_text(encoding="utf-8")
            for private in (Path.home().name, os.uname().nodename, "dummy-key"):
                assert private not in text, f"{name} contains {private!r}"
            FIXTURES.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(session, FIXTURES / f"{name}.jsonl")

        server.reply(*anthropic_reply("Hello"))
        server.reply(*anthropic_reply("Again"))
        record("text", "--no-tools")

        server.reply(
            MESSAGE_START,
            *anthropic_block(
                0,
                {"type": "tool_use", "id": "toolu_1", "name": "read", "input": {}},
                {"type": "input_json_delta", "partial_json": '{"path":"notes.txt"}'},
            ),
            *anthropic_stop("tool_use"),
        )
        server.reply(*anthropic_reply("Milk"))
        server.reply(*anthropic_reply("Again"))
        record("tool")
    finally:
        server.close()
        shutil.rmtree(root)


if __name__ == "__main__":
    generate()
