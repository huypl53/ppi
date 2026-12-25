"""The settings under `compaction`, and the warning if none of them can work."""

import json
from pathlib import Path
from typing import Any

import pytest
from fake_server import (
    OPENAI_USAGE,
    FakeServer,
    openai_call,
    openai_chunk,
    openai_reply,
    openai_tools,
)
from test_cli import run
from test_resume import USAGE, answer, text, user, write
from test_retry import outline, refusal
from test_sessions import Entry, read

from ppi import SettingsError, create_agent_session, import_session

PRICES = {"input": 1, "output": 1, "cacheRead": 0, "cacheWrite": 0}
WINDOWS = {"big": 100_000, "other": 100_000, "small": 32_000}
TOO_LONG = refusal("prompt is too long: 9 tokens > 8 maximum")


@pytest.fixture(autouse=True)
def key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROXY_KEY", "fake")


def configure(server: FakeServer, compaction: object = None, **unknown: Any) -> Path:
    """Write the settings of the user. `unknown` is a model without a context window."""
    models: list[dict[str, Any]] = [
        {"id": name, "contextWindow": window, "cost": PRICES}
        for name, window in WINDOWS.items()
    ]
    provider = {
        "baseUrl": f"{server.url}/v1",
        "apiKey": "$PROXY_KEY",
        "models": [*models, {"id": "unknown", **unknown}],
    }
    settings: dict[str, Any] = {"providers": {"proxy": provider}}
    if compaction is not None:
        settings["compaction"] = compaction
    path = Path.home() / ".ppi" / "settings.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(settings), encoding="utf-8")
    return path


def counted(parts: list[Any], tokens: int) -> list[Any]:
    """The answer, after which the server counts so many tokens in the conversation."""
    usage = OPENAI_USAGE | {"prompt_tokens": tokens - 200, "total_tokens": tokens}
    return [*parts[:-2], openai_chunk(choices=[], usage=usage), parts[-1]]


def history(tmp_path: Path) -> Path:
    """A session with about 4,000 tokens in each turn, and 7 entries before the next."""
    said = [
        entry
        for number in range(6)
        for entry in (
            user([text(f"{number} {'x' * 16_000}")]),
            answer(
                text("Yes"),
                provider="proxy",
                model="big",
                # Too few, so that what the server counts next decides.
                usage=USAGE | {"totalTokens": 1_000},
            ),
        )
    ]
    return import_session(write(tmp_path / "long.jsonl", *said))


def added(path: Path) -> list[str]:
    return [
        kind
        for kind in outline(read(path)[13:])
        if kind not in ("model_change", "thinking_level_change")
    ]


def check(
    server: FakeServer,
    tmp_path: Path,
    tokens: int,
    model: str = "big",
    *,
    compacts: bool,
) -> None:
    """Whether the real command compacts between two prompts at so many tokens."""
    path = history(tmp_path)
    server.requests.clear()
    server.reply(*counted(openai_reply("Sure"), tokens))
    if compacts:
        server.reply(*openai_reply("Summary"))
    server.reply(*openai_reply("Next"))
    for said, expected in (("Go on", "Sure\n"), ("And now", "Next\n")):
        done = run("--session", str(path), "--model", f"proxy/{model}", "-p", said)
        assert (done.returncode, done.stdout) == (0, expected), done.stderr
    found = added(path)
    assert found[:3] == ["system", "user", "stop"]
    assert found[-2:] == ["user", "stop"]
    assert found.count("compaction") == compacts
    assert ("Summary" in json.dumps(server.requests[-1].body)) == compacts
    assert len(server.requests) == 2 + compacts
    path.unlink()


@pytest.mark.parametrize(
    ("compaction", "model", "limit"),
    [
        (None, "big", 83_616),
        (None, "small", 16_000),
        ({"thresholdPercent": 50}, "big", 50_000),
        ({"thresholdPercent": 50, "reserveTokens": 90_000}, "big", 50_000),
        ({"thresholdPercent": 90}, "big", 90_000),
        ({"reserveTokens": 60_000}, "big", 40_000),
        ({"reserveTokens": 60_000}, "small", 16_000),
        ({"reserveTokens": 0}, "big", 100_000),
    ],
)
def test_when_a_conversation_is_compacted(
    server: FakeServer, tmp_path: Path, compaction: object, model: str, limit: int
) -> None:
    configure(server, compaction)
    check(server, tmp_path, limit, model, compacts=False)
    check(server, tmp_path, limit + 1, model, compacts=True)


def test_the_values_of_one_model_win_for_it_alone(
    server: FakeServer, tmp_path: Path
) -> None:
    configure(
        server,
        {
            "thresholdPercent": 50,
            "modelOverrides": {
                "proxy/big": {"thresholdPercent": 70},
                "proxy/small": {"keepRecentTokens": 100},
            },
        },
    )
    check(server, tmp_path, 69_000, compacts=False)
    check(server, tmp_path, 71_000, compacts=True)
    check(server, tmp_path, 49_000, "other", compacts=False)
    check(server, tmp_path, 51_000, "other", compacts=True)
    # What an override leaves out is as for all models.
    check(server, tmp_path, 15_900, "small", compacts=False)
    check(server, tmp_path, 16_100, "small", compacts=True)


def test_it_happens_between_a_result_and_the_next_request(
    server: FakeServer, tmp_path: Path
) -> None:
    configure(server, {"thresholdPercent": 50})
    path = history(tmp_path)
    call = openai_call("bash", '{"command": "echo hi"}', index=0, id="call_1")
    server.reply(*counted(openai_tools([call]), 51_000))
    server.reply(*openai_reply("Summary"))
    server.reply(*openai_reply("Done"))
    done = run("--session", str(path), "-p", "Go on")
    assert (done.returncode, done.stdout) == (0, "Done\n"), done.stderr
    assert added(path) == [
        *("system", "user", "toolUse", "toolResult", "compaction", "stop")
    ]
    sent = server.requests[-1].body["messages"]
    assert "Summary" in json.dumps(sent)
    assert sent[-1]["role"] == "tool"


@pytest.mark.parametrize(
    ("keep", "first"),
    # Whole turns of 4,000 tokens, so a little more than what is asked for.
    [(None, "1 x"), (13_000, "2 x"), (5_000, "4 x"), (0, "Yes")],
)
async def test_how_much_stays_word_for_word(
    server: FakeServer, tmp_path: Path, keep: int | None, first: str
) -> None:
    given = {} if keep is None else {"keepRecentTokens": keep}
    configure(server, given)
    path = history(tmp_path)
    # A turn that is cut in two gets a summary of its own.
    for _ in range(2):
        server.reply(*openai_reply("Summary"))
    async with await create_agent_session(session_file=path, discover=True) as session:
        await session.compact()
    entries = read(path)
    (compaction,) = [entry for entry in entries if entry["type"] == "compaction"]
    kept: Entry = next(e for e in entries if e["id"] == compaction["firstKeptEntryId"])
    assert kept["message"]["content"][0]["text"][:3] == first


@pytest.mark.parametrize(
    "compaction",
    [
        None,
        {"thresholdPercent": 70, "keepRecentTokens": 20_000},
        {"thresholdPercent": 50, "keepRecentTokens": 100_000},
        {"reserveTokens": 40_000},
    ],
)
def test_small_model_is_not_compacted_before_every_answer(
    server: FakeServer, tmp_path: Path, compaction: object
) -> None:
    configure(server, compaction)
    path = history(tmp_path)
    arguments = ("--session", str(path), "--model", "proxy/small", "-p", "Go on")
    server.reply(*counted(openai_reply("Sure"), 24_000))
    server.reply(*openai_reply("Summary"))
    assert run(*arguments).returncode == 0
    for tokens in (15_000, 15_100, 15_200):
        server.reply(*counted(openai_reply("Sure"), tokens))
        assert run(*arguments).stdout == "Sure\n"
        # The count is one that a real server could give.
        assert len(json.dumps(server.requests[-1].body)) / 4 < tokens
    assert added(path).count("compaction") == 1


async def test_disabled_nothing_happens_by_itself(
    server: FakeServer, tmp_path: Path
) -> None:
    configure(server, {"enabled": False, "thresholdPercent": 50})
    check(server, tmp_path, 99_000, compacts=False)
    path = history(tmp_path)
    server.reply(TOO_LONG, status=400)
    done = run("--session", str(path), "-p", "Go on")
    assert done.returncode == 1
    assert "prompt is too long" in done.stderr
    assert added(path) == ["system", "user", "error"]

    server.reply(*openai_reply("Summary"))
    async with await create_agent_session(session_file=path, discover=True) as session:
        await session.compact()
    assert added(path)[-1] == "compaction"


@pytest.mark.parametrize(
    ("compaction", "name"),
    [
        *(
            ({"thresholdPercent": value}, "compaction.thresholdPercent must be")
            for value in (0, 100, "70%", True, None, float("nan"))
        ),
        (
            {"modelOverrides": {"proxy/other": {"thresholdPercent": 0}}},
            'compaction.modelOverrides["proxy/other"].thresholdPercent must be',
        ),
        ({"reserveTokens": -1}, "compaction.reserveTokens must be"),
        ({"keepRecentTokens": 1.5}, "compaction.keepRecentTokens must be"),
        ({"enabled": "no"}, "compaction.enabled must be"),
        ({"modelOverrides": {"a/b": 5}}, 'compaction.modelOverrides["a/b"] must be'),
        (70, "compaction must be"),
    ],
)
def test_wrong_value_is_an_error_at_the_start(
    server: FakeServer, compaction: object, name: str
) -> None:
    path = configure(server, compaction)
    done = run("--model", "proxy/big", "-p", "Hi")
    assert (done.returncode, done.stdout) == (1, "")
    assert name in done.stderr
    assert str(path) in done.stderr
    assert not server.requests


def test_unknown_context_window_is_said_once(server: FakeServer) -> None:
    configure(server, {"thresholdPercent": 50})
    call = openai_call("bash", '{"command": "echo hi"}', index=0, id="call_1")
    server.reply(*counted(openai_tools([call]), 184_000))
    server.reply(*counted(openai_reply("Done"), 184_100))
    done = run("--model", "proxy/unknown", "-p", "Hi")
    assert (done.returncode, done.stdout) == (0, "Done\n")
    assert done.stderr.count("Warning") == 1
    assert "prices of proxy/unknown are not known" in done.stderr
    assert "context window is not known" in done.stderr
    assert "contextWindow of the model in providers.proxy.models" in done.stderr


def test_known_context_window_is_not_mentioned(server: FakeServer) -> None:
    configure(server, contextWindow=100_000)
    server.reply(*openai_reply("Done"))
    done = run("--model", "proxy/unknown", "-p", "Hi")
    assert "prices of proxy/unknown are not known" in done.stderr
    assert "context" not in done.stderr
    server.reply(*openai_reply("Done"))
    assert run("--model", "proxy/big", "-p", "Hi").stderr == ""


def test_settings_of_a_project_win(server: FakeServer, tmp_path: Path) -> None:
    configure(server, {"thresholdPercent": 90, "keepRecentTokens": 5_000})
    project = Path(".ppi/settings.json")
    project.parent.mkdir()
    project.write_text('{"compaction": {"thresholdPercent": 50}}', encoding="utf-8")
    for approval, expected in ((["--approve"], True), ([], False)):
        path = history(tmp_path)
        server.reply(*counted(openai_reply("Sure"), 51_000))
        if expected:
            server.reply(*openai_reply("Summary"))
        done = run("--session", str(path), *approval, "-p", "Go on")
        assert done.returncode == 0, done.stderr
        assert ("compaction" in added(path)) == expected
        path.unlink()


async def test_reload_takes_new_settings_and_refuses_wrong_ones(
    server: FakeServer, tmp_path: Path
) -> None:
    configure(server, {"thresholdPercent": 90})
    path = history(tmp_path)
    async with await create_agent_session(session_file=path, discover=True) as session:
        server.reply(*counted(openai_reply("Sure"), 51_000))
        await session.prompt("Go on")
        assert "compaction" not in added(path)

        configure(server, {"thresholdPercent": 0})
        with pytest.raises(SettingsError, match=r"compaction\.thresholdPercent"):
            await session.reload()
        # Nothing has changed, so it goes on.
        server.reply(*counted(openai_reply("Sure"), 52_000))
        await session.prompt("Go on")
        assert "compaction" not in added(path)

        configure(server, {"thresholdPercent": 50})
        await session.reload()
        server.reply(*openai_reply("Summary"))
        server.reply(*openai_reply("Sure"))
        await session.prompt("Go on")
    assert added(path)[-3:] == ["compaction", "user", "stop"]
