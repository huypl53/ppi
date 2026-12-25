"""A setting whose name is misspelled is warned about, not ignored (#55)."""

import json
import re
import time
from pathlib import Path
from typing import Any, ClassVar

import pytest
from fake_server import FakeServer, anthropic_reply
from test_cli import run

from ppi import ExtensionAPI, _builtin, _models, create_agent_session, load_settings
from ppi._names import ANY, NAMES, Names, misspelled


def settings() -> Path:
    return Path.home() / ".ppi" / "settings.json"


def put(path: Path, content: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = content if isinstance(content, str) else json.dumps(content)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def answered(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))


def warning(result: str) -> str:
    """The one line of stderr that warns about a name."""
    lines = [line for line in result.splitlines() if "is not a setting" in line]
    assert len(lines) == 1, result
    return lines[0]


@pytest.mark.parametrize(
    ("given", "written", "meant"),
    [
        (
            {"extensions": ["builtin:fallback"], "fallbackModel": ["a/b"]},
            "fallbackModel",
            "fallbackModels",
        ),
        (
            {"extensions": ["builtin:loop_guard"], "loopGaurdLimit": 4},
            "loopGaurdLimit",
            "loopGuardLimit",
        ),
        ({"defualtModel": "claude-haiku-5-5"}, "defualtModel", "defaultModel"),
        ({"retry": {"maxRetry": 0}}, "retry.maxRetry", "maxRetries"),
        ({"DefaultModel": "claude-haiku-5-5"}, "DefaultModel", "defaultModel"),
        ({"extentions": []}, "extentions", "extensions"),
        (
            {"providers": {"acme": {"baseUrl": "http://x/v1", "apiKe": "$KEY"}}},
            "providers.acme.apiKe",
            "apiKey",
        ),
        (
            {
                "providers": {
                    "acme": {
                        "baseUrl": "http://x/v1",
                        "models": [{"id": "m", "contextwindow": 1000}],
                    }
                }
            },
            "providers.acme.models.contextwindow",
            "contextWindow",
        ),
        (
            {
                "providers": {
                    "acme": {
                        "baseUrl": "http://x/v1",
                        "models": [
                            {
                                "id": "m",
                                "cost": {
                                    "input": 1,
                                    "output": 2,
                                    "cacheRead": 0,
                                    "cacheWrite": 0,
                                    "tierss": [],
                                },
                            }
                        ],
                    }
                }
            },
            "providers.acme.models.cost.tierss",
            "tiers",
        ),
        (
            {"compaction": {"thresholdPct": 70}},
            "compaction.thresholdPct",
            "thresholdPercent",
        ),
        (
            {"compaction": {"keepRecentToken": 20000}},
            "compaction.keepRecentToken",
            "keepRecentTokens",
        ),
    ],
)
def test_a_misspelled_setting_is_warned_about(
    answered: None, given: dict, written: str, meant: str
) -> None:
    put(settings(), given)
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Hello\n")
    line = warning(result.stderr)
    assert str(settings()) in line
    inside = written.rpartition(".")[0]
    meant = f"{inside}.{meant}" if inside else meant
    assert f'"{written}" is not a setting. Did you mean "{meant}"?' in line


def test_two_mistakes_give_two_warnings(answered: None) -> None:
    put(settings(), {"defualtModel": "claude-haiku-5-5", "extentions": []})
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Hello\n")
    lines = [line for line in result.stderr.splitlines() if "is not a setting" in line]
    assert len(lines) == 2, result.stderr
    assert '"defualtModel"' in lines[0] and '"defaultModel"' in lines[0]
    assert '"extentions"' in lines[1] and '"extensions"' in lines[1]


def test_each_file_names_its_own_path(answered: None) -> None:
    put(settings(), {"defualtModel": "claude-haiku-5-5"})
    put(Path(".ppi/settings.json"), {"extentions": []})
    result = run("-a", "-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Hello\n")
    lines = [line for line in result.stderr.splitlines() if "is not a setting" in line]
    assert len(lines) == 2, result.stderr
    assert str(settings()) in lines[0] and '"defualtModel"' in lines[0]
    path = str(Path(".ppi/settings.json"))
    assert path in lines[1] and '"extentions"' in lines[1]


def test_the_right_name_beside_the_wrong_one_is_no_warning(answered: None) -> None:
    put(settings(), {"defualtModel": "x", "defaultModel": "claude-haiku-5-5"})
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Hello\n")
    assert "is not a setting" not in result.stderr


def test_no_warning_for_a_name_that_is_not_nearly_one(answered: None) -> None:
    # `retri` and `extension` would warn at the top, where `retry` and `extensions` are
    # the only settings near them. They are the user's only inside `providers` and
    # `presets`, where the names of a provider and of a preset are theirs.
    put(
        settings(),
        {
            "myExtension": {},
            "jobs": 2,
            "providers": {"retri": {"baseUrl": "http://x/v1"}},
            "presets": {"extension": {"model": "claude-haiku-5-5", "thinking": "low"}},
        },
    )
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Hello\n")
    assert result.stderr == ""


def test_no_warning_for_a_project_that_is_not_trusted(server: FakeServer) -> None:
    server.reply(*anthropic_reply("Hello"))
    put(Path(".ppi/settings.json"), {"defualtModel": "claude-haiku-5-5"})
    result = run("-p", "Hi")
    assert (result.returncode, result.stdout) == (0, "Hello\n")
    assert "is not a setting" not in result.stderr
    assert "is not trusted" in result.stderr


def test_json_mode_keeps_stdout_valid(answered: None) -> None:
    put(settings(), {"defualtModel": "claude-haiku-5-5"})
    result = run("--mode", "json", "Hi")
    assert result.returncode == 0
    assert "is not a setting" in result.stderr
    lines = [json.loads(line) for line in result.stdout.splitlines()]
    assert lines[0]["type"] == "session"


def test_the_terminal_warns_at_the_start_and_after_reload_until_it_is_repaired(
    server: FakeServer,
) -> None:
    from test_interactive import opened

    put(settings(), {"defualtModel": "claude-haiku-5-5"})
    with opened() as window:
        window.wait("is not a setting")
        window.send("/reload")
        window.wait("Loaded the settings again")
        assert window.text.count("is not a setting") == 2
        put(settings(), {"defaultModel": "claude-haiku-5-5"})
        before = window.text.count("Loaded the settings again")
        window.send("/reload")
        limit = time.monotonic() + 10
        while window.text.count("Loaded the settings again") == before:
            window._read(0.1)
            assert time.monotonic() < limit, window.text
        window.send("/quit")
        assert window.leave() == 0
        assert window.text.count("is not a setting") == 2


async def test_the_settings_of_an_application(server: FakeServer) -> None:
    """They have no file to name, and the ones on disk are not looked at."""
    put(settings(), {"extentions": []})
    async with await create_agent_session(
        settings={"defualtModel": "claude-haiku-5-5"}, persist=False
    ) as session:
        expected = [
            'The settings: "defualtModel" is not a setting. Did you mean "defaultModel"?'
        ]
        assert session.warnings == expected
        await session.reload()
        assert session.warnings == expected


def test_the_settings_that_are_loaded_are_only_those_of_the_file(
    server: FakeServer,
) -> None:
    put(settings(), {"defualtModel": "x"})
    assert load_settings() == {"defualtModel": "x"}


def examples() -> list[dict]:
    root = Path(__file__).parent.parent
    texts = [
        p.read_text("utf-8") for p in (root / "README.md", *root.glob("docs/**/*.md"))
    ]
    blocks = [b for t in texts for b in re.findall(r"```json\n(.*?)```", t, re.DOTALL)]
    return [e for b in blocks if isinstance(e := json.loads(b), dict)]


def test_the_examples_in_the_docs_have_no_wrong_name() -> None:
    found = examples()
    assert len(found) >= 6
    assert [misspelled(example, "docs") for example in found] == [[]] * len(found)


class Watched(dict):
    """Notes the names that are looked up in it."""

    read: ClassVar[set[str]] = set()

    def get(self, name: object, default: object = None, /) -> Any:
        self.read.add(str(name))
        return super().get(name, default)

    def __contains__(self, name: object) -> bool:
        self.read.add(str(name))
        return super().__contains__(name)

    def __getitem__(self, name: str) -> Any:
        self.read.add(name)
        return super().__getitem__(name)


def every(names: Names) -> set[str]:
    return {n for name, inner in names.items() for n in (name, *every(inner))}


async def test_every_name_that_is_read_is_known(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """So that a new setting cannot be forgotten in `NAMES`."""
    monkeypatch.setattr(Watched, "read", set())
    original = _models._object
    monkeypatch.setattr(_models, "_object", lambda *a: Watched(original(*a)))
    monkeypatch.setattr(
        ExtensionAPI, "get_settings", lambda pi: Watched(pi._host.models._settings)
    )
    prices = {"input": 1, "output": 1, "cacheRead": 1, "cacheWrite": 1}
    builtin = Path(_builtin.__file__).parent.iterdir()
    given = {
        "extensions": [
            f"builtin:{p.stem}" for p in builtin if not p.name.startswith("_")
        ],
        "compaction": {"modelOverrides": {"a/b": {}}},
        "providers": {
            "acme": {
                "baseUrl": "http://x/v1",
                "models": [
                    {
                        "id": "m",
                        "cost": {
                            **prices,
                            "tiers": [{**prices, "inputTokensAbove": 1}],
                        },
                    }
                ],
            }
        },
    }
    async with await create_agent_session(
        settings=Watched(given), persist=False
    ) as session:
        assert len(session.extensions) >= 8
    chosen = {"acme", "a/b", "anthropic", "openai"}
    assert Watched.read - chosen - every(NAMES) == set()
    # And the other way round: a name that nothing reads would be suggested in vain.
    assert every(NAMES) - {ANY} - Watched.read == set()
