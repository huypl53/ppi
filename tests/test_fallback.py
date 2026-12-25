"""The built-in extension `fallback`: go on with another model when one keeps failing."""

import json
import signal
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, openai_call, openai_reply, openai_tools
from test_builtin import put
from test_cli import PPI, run
from test_guides import examples
from test_interactive import started as terminal
from test_sessions import read

NAME = "builtin:fallback"
SETTING = "fallbackModels"
GUIDE = "docs/reference/built-in-extensions.md"
FIRST, SECOND, THIRD = "first", "second", "third"
OVERLOADED = json.dumps({"error": {"message": "Overloaded"}})
EDIT = {"path": "made.txt", "content": "from the second model\n"}
ON = {"extensions": [NAME], "fallbackModels": [FIRST, SECOND]}


@pytest.fixture
def settings(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("LOCAL_KEY", "local-secret")
    return {
        "defaultProvider": "local",
        "defaultModel": FIRST,
        "retry": {"baseDelayMs": 20},
        "providers": {
            "local": {
                "baseUrl": f"{server.url}/v1",
                "apiKey": "$LOCAL_KEY",
                "models": [{"id": FIRST}, {"id": SECOND}, {"id": THIRD}],
            }
        },
    }


def saved() -> Path:
    (path,) = (Path.home() / ".ppi" / "sessions").glob("*/*.jsonl")
    return path


def outline(path: Path) -> list[str]:
    """The entries that matter, as "type" or "message:stopReason"."""
    found = []
    for entry in read(path):
        if entry["type"] == "message":
            role = entry["message"]["role"]
            if role == "assistant":
                reason = entry["message"]["stopReason"]
                found.append(f"{role}:{entry['message']['model']}:{reason}")
            elif role == "toolResult":
                found.append("toolResult")
        elif entry["type"] == "model_change":
            found.append(f"model_change:{entry['modelId']}")
    return found


def writing(server: FakeServer) -> None:
    """Let the model write the file, then answer."""
    server.reply(*openai_tools([openai_call("write", json.dumps(EDIT))]))
    server.reply(*openai_reply("Done by the second"))


def test_second_model_goes_on_with_the_work(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    put(Path.home() / ".ppi" / "settings.json", settings | ON)
    for _ in range(4):
        server.reply(OVERLOADED, status=529)
    writing(server)
    result = run("-p", "Write made.txt")
    assert (result.returncode, result.stdout) == (0, "Done by the second\n"), (
        result.stderr
    )
    assert Path("made.txt").read_text("utf-8") == "from the second model\n"
    found = outline(saved())
    assert found == [
        f"model_change:{FIRST}",
        *[f"assistant:{FIRST}:error"] * 4,
        f"model_change:{SECOND}",
        f"assistant:{SECOND}:toolUse",
        "toolResult",
        f"assistant:{SECOND}:stop",
    ]
    assert [request.body["model"] for request in server.requests] == [FIRST] * 4 + [
        SECOND
    ] * 2


def down(settings: dict[str, Any]) -> None:
    put(Path.home() / ".ppi" / "settings.json", settings | ON)


def models_asked(server: FakeServer) -> list[str]:
    return [request.body["model"] for request in server.requests]


def test_one_failure_then_an_answer_switches_nothing(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    down(settings)
    server.reply(OVERLOADED, status=529)
    server.reply(*openai_reply("Fine"))
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Fine\n"), result.stderr
    assert outline(saved()) == [
        f"model_change:{FIRST}",
        f"assistant:{FIRST}:error",
        f"assistant:{FIRST}:stop",
    ]
    assert models_asked(server) == [FIRST, FIRST]


def test_a_wrong_key_is_shown_and_switches_nothing(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    down(settings)
    server.reply(json.dumps({"error": {"message": "Bad key"}}), status=401)
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, ""), result.stderr
    assert "401: Bad key" in result.stderr
    assert "Check the key in LOCAL_KEY" in result.stderr
    assert outline(saved()) == [f"model_change:{FIRST}", f"assistant:{FIRST}:error"]
    assert models_asked(server) == [FIRST]


def test_all_models_fail_each_is_tried_with_its_retries(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    down(settings)
    for text in ("Overloaded one", "Overloaded two"):
        for _ in range(4):
            server.reply(json.dumps({"error": {"message": text}}), status=529)
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, ""), result.stderr
    assert "error 529: Overloaded two" in result.stderr
    assert models_asked(server) == [FIRST] * 4 + [SECOND] * 4
    assert outline(saved()) == [
        f"model_change:{FIRST}",
        *[f"assistant:{FIRST}:error"] * 4,
        f"model_change:{SECOND}",
        *[f"assistant:{SECOND}:error"] * 4,
    ]


def test_old_failures_in_the_session_do_not_make_one_count(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    down(settings)
    for _ in range(3):
        server.reply(OVERLOADED, status=529)
    server.reply(*openai_reply("One"))
    assert run("-p", "First").returncode == 0
    server.reply(OVERLOADED, status=529)
    server.reply(*openai_reply("Two"))
    result = run("-c", "-p", "Second")
    assert (result.returncode, result.stdout) == (0, "Two\n"), result.stderr
    assert outline(saved()) == [
        f"model_change:{FIRST}",
        *[f"assistant:{FIRST}:error"] * 3,
        f"assistant:{FIRST}:stop",
        f"assistant:{FIRST}:error",
        f"assistant:{FIRST}:stop",
    ]


def test_a_tool_that_ran_does_not_run_again(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    down(settings)
    server.reply(*openai_tools([openai_call("write", json.dumps(EDIT))]))
    for _ in range(4):
        server.reply(OVERLOADED, status=529)
    server.reply(*openai_reply("Done by the second"))
    result = run("-p", "Write made.txt")
    assert (result.returncode, result.stdout) == (0, "Done by the second\n"), (
        result.stderr
    )
    assert Path("made.txt").read_text("utf-8") == EDIT["content"]
    assert outline(saved()) == [
        f"model_change:{FIRST}",
        f"assistant:{FIRST}:toolUse",
        "toolResult",
        *[f"assistant:{FIRST}:error"] * 4,
        f"model_change:{SECOND}",
        f"assistant:{SECOND}:stop",
    ]
    assert models_asked(server).count(SECOND) == 1


def test_a_name_that_is_not_known_is_an_error_at_the_start(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    """As `presets` does: the user is told at the start, and no request goes out."""
    put(
        Path.home() / ".ppi" / "settings.json",
        settings | {"extensions": [NAME], "fallbackModels": [FIRST, "nonsense"]},
    )
    server.reply(*openai_reply("WRONG"))
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, ""), result.stderr
    assert "nonsense" in result.stderr
    assert SETTING in result.stderr
    assert server.requests == []


def test_ctrl_c_during_the_wait_switches_nothing(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    # Long enough to press the keys.
    down(settings | {"retry": {}})
    server.reply(OVERLOADED, status=529)
    server.reply(*openai_reply("Fine"))
    with subprocess.Popen(
        [PPI, "-p", "Hi"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
    ) as process:
        assert process.stderr
        # Read only until the notice, or the wait is over before the signal is sent.
        for _ in range(4):
            line = process.stderr.readline()
            if b"Retrying in 2 s (1 of 3)" in line:
                break
        else:
            pytest.fail(f"no retry notice in {line!r}")
        process.send_signal(signal.SIGINT)
        out, _ = process.communicate(timeout=10)
    assert (out, process.returncode) == (b"", -signal.SIGINT)
    assert outline(saved()) == [
        f"model_change:{FIRST}",
        f"assistant:{FIRST}:error",
        f"assistant:{FIRST}:aborted",
    ]
    assert models_asked(server) == [FIRST]


def overloads(server: FakeServer, times: int, text: str = "Overloaded") -> None:
    for _ in range(times):
        server.reply(json.dumps({"error": {"message": text}}), status=529)


def test_each_model_gets_its_own_retries_and_the_last_one_stays(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    put(
        Path.home() / ".ppi" / "settings.json",
        settings | {"extensions": [NAME], "fallbackModels": [FIRST, SECOND, THIRD]},
    )
    overloads(server, 4, "One is down")
    overloads(server, 4, "Two is down")
    server.reply(*openai_reply("Third"))
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Third\n"), result.stderr
    assert models_asked(server) == [FIRST] * 4 + [SECOND] * 4 + [THIRD]
    assert outline(saved()) == [
        f"model_change:{FIRST}",
        *[f"assistant:{FIRST}:error"] * 4,
        f"model_change:{SECOND}",
        *[f"assistant:{SECOND}:error"] * 4,
        f"model_change:{THIRD}",
        f"assistant:{THIRD}:stop",
    ]
    # The model that was switched to stays, and the user was told each time.
    assert result.stderr.count("Going on with") == 2
    overloads(server, 1)
    server.reply(*openai_reply("Still third"))
    again = run("-c", "-p", "Again")
    assert (again.returncode, again.stdout) == (0, "Still third\n"), again.stderr
    assert models_asked(server)[-2:] == [THIRD, THIRD]
    assert [e for e in read(saved()) if e["type"] == "model_change"][-1][
        "modelId"
    ] == THIRD


def test_a_model_that_is_not_in_the_list_ends_with_the_error(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    put(
        Path.home() / ".ppi" / "settings.json",
        settings
        | {
            "extensions": [NAME],
            "fallbackModels": [FIRST, SECOND],
            "defaultModel": THIRD,
        },
    )
    overloads(server, 4, "Third is down")
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, ""), result.stderr
    assert "error 529: Third is down" in result.stderr
    assert outline(saved()) == [
        f"model_change:{THIRD}",
        *[f"assistant:{THIRD}:error"] * 4,
    ]
    assert models_asked(server) == [THIRD] * 4


def test_a_refused_request_is_not_switched(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    down(settings)
    server.reply(
        json.dumps(
            {"error": {"message": "No such field", "type": "invalid_request_error"}}
        ),
        status=400,
    )
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, ""), result.stderr
    assert "error 400: No such field" in result.stderr
    assert outline(saved()) == [f"model_change:{FIRST}", f"assistant:{FIRST}:error"]
    assert models_asked(server) == [FIRST]


def test_a_setting_of_the_wrong_form_is_an_error(server: FakeServer) -> None:
    put(
        Path.home() / ".ppi" / "settings.json",
        {"extensions": [NAME], "fallbackModels": FIRST},
    )
    result = run("-p", "Hi")
    assert result.returncode == 1
    assert '"fallbackModels" in the settings must be a list' in result.stderr
    assert server.requests == []


def test_the_setting_as_the_guide_gives_it(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The JSON example of docs/reference/built-in-extensions.md, as it is written.

    It is read from the file, so that the guide cannot drift from what works. A provider
    and the default model are added around it, which a user has anyway.
    """
    monkeypatch.setenv("PROXY_KEY", "secret")
    (block,) = [
        code
        for code in examples(GUIDE, "json")
        if SETTING in code and json.loads(code)[SETTING]
    ]
    example = json.loads(block)
    assert example["extensions"] == [NAME]
    models = example[SETTING]
    put(
        Path.home() / ".ppi" / "settings.json",
        {
            "defaultProvider": "proxy",
            "retry": {"baseDelayMs": 20},
            "defaultModel": models[0].split("/")[1],
            "providers": {
                "proxy": {
                    "baseUrl": f"{server.url}/v1",
                    "apiKey": "$PROXY_KEY",
                    "models": [{"id": name.split("/")[1]} for name in models],
                }
            },
            **example,
        },
    )
    overloads(server, 8)
    server.reply(*openai_reply("Luna answers"))
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Luna answers\n"), result.stderr
    assert models_asked(server) == ["glm-5.3-flash"] * 4 + ["claude-fable-5"] * 4 + [
        "gpt-6-luna"
    ]
    assert [e["modelId"] for e in read(saved()) if e["type"] == "model_change"] == [
        m.split("/")[1] for m in models
    ]


def test_the_terminal_tells_of_the_switch_and_goes_on(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    down(settings)
    overloads(server, 4)
    server.reply(*openai_reply("Done by the second"))
    with terminal(PPI) as window:

        def read_until(is_there: Callable[[str], bool], seconds: float) -> str:
            """`Window.wait` knows only the providers of other tests, so poll here."""
            limit = time.monotonic() + seconds
            while not is_there(window.text):
                window._read(max(limit - time.monotonic(), 0.01))
                assert time.monotonic() < limit, window.text
            return window.text

        # The status line is drawn last, after what moved up above the prompt.
        read_until(lambda text: "local/first" in text.rpartition("\n")[2], 10)
        window.send("Hi")
        read_until(lambda text: "Going on with local/second" in text, 30)
        read_until(lambda text: "Done by the second" in text, 30)
        text = read_until(lambda text: "Ctrl-C to" not in text.rpartition("\n")[2], 30)
        window.send("/quit")
    assert "Done by the second" in text, text
    assert "Retrying in 0.02 s (1 of 3)" in text
    assert "local/first keeps failing. Going on with local/second." in text
    assert "[builtin:fallback]" in text
    assert outline(saved())[-2:] == [
        f"model_change:{SECOND}",
        f"assistant:{SECOND}:stop",
    ]


def test_an_answer_that_does_not_fit_is_not_switched(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    """A compaction makes ppi send the request again, which is no outage."""
    down(settings)
    too_long = json.dumps(
        {"error": {"message": "prompt is too long", "type": "context_length_exceeded"}}
    )
    server.reply(*openai_reply("One"))
    server.reply(too_long, status=400)
    server.reply(*openai_reply("Summary"))
    server.reply(too_long, status=400)
    assert run("-p", "Hi").returncode == 0
    result = run("-c", "-p", "More")
    assert (result.returncode, result.stdout) == (1, ""), result.stderr
    assert "error 400: prompt is too long" in result.stderr
    assert models_asked(server) == [FIRST] * 4
    assert "compaction" in [e["type"] for e in read(saved())]
    assert [e["modelId"] for e in read(saved()) if e["type"] == "model_change"] == [
        FIRST
    ]


def bad_key(server: FakeServer) -> None:
    server.reply(json.dumps({"error": {"message": "Bad key"}}), status=401)


def ran_tool() -> dict[str, Any]:
    return openai_call("bash", json.dumps({"command": "echo x >> runs"}))


def test_a_wrong_key_after_a_tool_ran_does_not_switch(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    """One 529, a tool, then a 401. The tool ends the count of the failed request."""
    down(settings)
    overloads(server, 1)
    server.reply(*openai_tools([ran_tool()]))
    bad_key(server)
    server.reply(*openai_reply("WRONG"))
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (1, ""), result.stderr
    assert "error 401" in result.stderr
    assert models_asked(server) == [FIRST] * 3
    assert Path("runs").read_text("utf-8") == "x\n"


def test_a_wrong_key_on_a_retry_does_not_switch(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    """A 529, then a 401. One retry is not all of them, and the 401 is no outage."""
    down(settings)
    overloads(server, 1)
    bad_key(server)
    server.reply(*openai_reply("WRONG"))
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (1, ""), result.stderr
    assert "error 401" in result.stderr
    assert models_asked(server) == [FIRST, FIRST]
    assert [e for e in read(saved()) if e["type"] == "model_change"][-1]["modelId"] == (
        FIRST
    )


def test_a_wrong_key_after_all_retries_does_not_switch(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    down(settings)
    overloads(server, 3)
    bad_key(server)
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (1, ""), result.stderr
    assert "error 401" in result.stderr
    assert models_asked(server) == [FIRST] * 4


@pytest.mark.parametrize(
    ("retry", "tries"), [({"maxRetries": 0}, 1), ({"enabled": False}, 1), ({}, 4)]
)
def test_it_switches_after_as_many_retries_as_the_settings_say(
    server: FakeServer, settings: dict[str, Any], retry: dict[str, Any], tries: int
) -> None:
    """The second failure is an empty answer, which ppi takes for an outage too."""
    down(settings | {"retry": {"baseDelayMs": 20, **retry}})
    for number in range(tries):
        if number == 1:
            server.reply(*openai_reply(""))
        else:
            overloads(server, 1)
    server.reply(*openai_reply("By the second"))
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (0, "By the second\n"), result.stderr
    assert models_asked(server) == [FIRST] * tries + [SECOND]


def test_a_wrong_key_without_retries_does_not_switch(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    down(settings | {"retry": {"maxRetries": 0}})
    bad_key(server)
    assert run("-p", "Go").returncode == 1
    assert models_asked(server) == [FIRST]


def test_a_model_that_is_twice_in_the_list_is_tried_once(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    models = {"fallbackModels": [FIRST, SECOND, f"local/{FIRST}", THIRD]}
    down(settings | {"retry": {"maxRetries": 0}})
    path = Path.home() / ".ppi" / "settings.json"
    put(path, json.loads(path.read_text("utf-8")) | models)
    overloads(server, 6)
    assert run("-p", "Go").returncode == 1
    assert models_asked(server) == [FIRST, SECOND, THIRD]


def without_key(settings: dict[str, Any], *models: str) -> None:
    """The settings with the list `FIRST`, `nokey/<id>` for each of `models`, and
    `THIRD`, and a provider `nokey` whose key is not in the environment."""
    put(
        Path.home() / ".ppi" / "settings.json",
        settings
        | {
            "extensions": [NAME],
            "retry": {"maxRetries": 0},
            "fallbackModels": [FIRST, *(f"nokey/{m}" for m in models), THIRD],
            "providers": settings["providers"]
            | {
                "nokey": {
                    "baseUrl": "http://127.0.0.1:1/v1",
                    "apiKey": "$NO_SUCH_KEY",
                    "models": [{"id": m} for m in models],
                }
            },
        },
    )


def test_a_model_without_a_key_in_the_middle_is_left_out(
    server: FakeServer, settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reproduction of the issue: the model after the one without a key answers."""
    monkeypatch.delenv("NO_SUCH_KEY", raising=False)
    without_key(settings, "m")
    overloads(server, 1)
    server.reply(*openai_reply("By the third"))
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "By the third\n"), result.stderr
    assert "nokey/m" in result.stderr and "NO_SUCH_KEY" in result.stderr
    assert "failed in" not in result.stderr
    assert models_asked(server) == [FIRST, THIRD]
    assert outline(saved()) == [
        f"model_change:{FIRST}",
        f"assistant:{FIRST}:error",
        f"model_change:{THIRD}",
        f"assistant:{THIRD}:stop",
    ]


def test_two_models_without_a_key_in_a_row_are_both_left_out(
    server: FakeServer, settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NO_SUCH_KEY", raising=False)
    without_key(settings, "m", "n")
    overloads(server, 1)
    server.reply(*openai_reply("By the third"))
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "By the third\n"), result.stderr
    # Both are named, each with the cause and the fix.
    assert "nokey/m" in result.stderr and "nokey/n" in result.stderr
    assert result.stderr.count("left out") == 2
    assert result.stderr.count("NO_SUCH_KEY") == 2
    assert models_asked(server) == [FIRST, THIRD]
    assert outline(saved()) == [
        f"model_change:{FIRST}",
        f"assistant:{FIRST}:error",
        f"model_change:{THIRD}",
        f"assistant:{THIRD}:stop",
    ]


def test_a_model_without_a_key_at_the_end_ends_with_the_error(
    server: FakeServer, settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NO_SUCH_KEY", raising=False)
    without_key(settings, "m")
    path = Path.home() / ".ppi" / "settings.json"
    put(
        path,
        json.loads(path.read_text("utf-8")) | {"fallbackModels": [FIRST, "nokey/m"]},
    )
    overloads(server, 1, "First is down")
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (1, ""), result.stderr
    assert "nokey/m" in result.stderr and "NO_SUCH_KEY" in result.stderr
    assert "error 529: First is down" in result.stderr
    assert "failed in" not in result.stderr
    assert models_asked(server) == [FIRST]
    assert outline(saved()) == [f"model_change:{FIRST}", f"assistant:{FIRST}:error"]


def test_nothing_is_said_of_a_model_without_a_key_when_no_model_fails(
    server: FakeServer, settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NO_SUCH_KEY", raising=False)
    without_key(settings, "m")
    server.reply(*openai_reply("Fine"))
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Fine\n"), result.stderr
    assert "nokey" not in result.stderr
    assert "left out" not in result.stderr
    assert models_asked(server) == [FIRST]
    assert outline(saved()) == [
        f"model_change:{FIRST}",
        f"assistant:{FIRST}:stop",
    ]


def test_the_terminal_tells_of_the_model_left_out_and_the_next_prompt_works(
    server: FakeServer, settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NO_SUCH_KEY", raising=False)
    without_key(settings, "m")
    overloads(server, 1)
    server.reply(*openai_reply("Done by the third"))
    server.reply(*openai_reply("Still here"))
    with terminal(PPI) as window:

        def read_until(is_there: Callable[[str], bool], seconds: float) -> str:
            limit = time.monotonic() + seconds
            while not is_there(window.text):
                window._read(max(limit - time.monotonic(), 0.01))
                assert time.monotonic() < limit, window.text
            return window.text

        read_until(lambda text: "local/first" in text.rpartition("\n")[2], 10)
        window.send("Hi")
        text = read_until(
            lambda text: (
                "Done by the third" in text
                and "Ctrl-C to" not in text.rpartition("\n")[2]
            ),
            30,
        )
        # The prompt came back, and no text of a failed extension is on the screen.
        assert "nokey/m" in text and "NO_SUCH_KEY" in text, text
        assert "failed in" not in text, text
        window.send("More")
        text = read_until(
            lambda text: (
                "Still here" in text and "Ctrl-C to" not in text.rpartition("\n")[2]
            ),
            30,
        )
        window.send("/quit")
    assert "Still here" in text, text
    assert models_asked(server) == [FIRST, THIRD, THIRD]
    assert outline(saved()) == [
        f"model_change:{FIRST}",
        f"assistant:{FIRST}:error",
        f"model_change:{THIRD}",
        f"assistant:{THIRD}:stop",
        f"assistant:{THIRD}:stop",
    ]


def test_a_wrong_key_that_the_provider_refuses_still_does_not_switch(
    server: FakeServer, settings: dict[str, Any]
) -> None:
    """The second model has a key, but the provider refuses it: that is no outage."""
    down(settings)
    overloads(server, 4)
    # The second model answers with 401: a wrong key.
    server.reply(json.dumps({"error": {"message": "Bad key"}}), status=401)
    server.reply(*openai_reply("WRONG"))
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (1, ""), result.stderr
    assert "error 401: Bad key" in result.stderr
    assert models_asked(server) == [FIRST] * 4 + [SECOND]
