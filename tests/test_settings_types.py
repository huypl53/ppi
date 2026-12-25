"""A wrong type in the settings: the error names the file that holds it (#49)."""

import json
from pathlib import Path

import pytest
from fake_server import FakeServer, anthropic_reply
from test_cli import run
from test_trust import make

from ppi import create_agent_session


@pytest.fixture
def answered(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))


def test_a_wrong_type_in_the_user_settings_names_the_file(answered: None) -> None:
    make(Path.home() / ".ppi" / "settings.json", json.dumps({"defaultModel": 42}))
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert "Traceback" not in result.stderr
    assert ".ppi/settings.json" in result.stderr
    assert "defaultModel must be text" in result.stderr


def test_a_wrong_type_in_the_project_settings_names_the_file(answered: None) -> None:
    make(Path(".ppi/settings.json"), json.dumps({"defaultModel": 42}))
    result = run("-a", "-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert "Traceback" not in result.stderr
    assert ".ppi/settings.json" in result.stderr
    assert "defaultModel must be text" in result.stderr


def test_the_file_is_named_when_the_project_wins_with_a_wrong_type(
    answered: None,
) -> None:
    """The user's file is fine; the project's merged value is the wrong one."""
    make(
        Path.home() / ".ppi" / "settings.json",
        json.dumps({"defaultModel": "claude-opus-5-6"}),
    )
    make(Path(".ppi/settings.json"), json.dumps({"defaultModel": 42}))
    result = run("-a", "-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    assert ".ppi/settings.json" in result.stderr


async def test_the_sdk_error_names_the_file(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    (home / ".ppi").mkdir(parents=True)
    (home / ".ppi" / "settings.json").write_text(
        json.dumps({"defaultModel": 42}), encoding="utf-8"
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(Exception, match=r"settings\.json") as error:
        await create_agent_session(settings=None, discover=True, persist=False)
    assert "defaultModel must be text" in str(error.value)


def test_the_file_of_the_user_is_named_although_the_project_is_right(
    answered: None,
) -> None:
    make(Path.home() / ".ppi" / "settings.json", json.dumps({"defaultProvider": []}))
    make(Path(".ppi/settings.json"), json.dumps({"defaultModel": "claude-opus-5-6"}))
    result = run("-a", "-p", "Hi")
    assert (result.returncode, result.stdout) == (1, "")
    path = Path.home() / ".ppi" / "settings.json"
    assert result.stderr == f"Could not use {path}: defaultProvider must be text.\n"
