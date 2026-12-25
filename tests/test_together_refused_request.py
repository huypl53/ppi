"""Together: what `-p` says after a compaction that followed a refused request (#42).

The provider refuses a request because the conversation is too long. `ppi` compacts it
and sends the request again, and says so on stderr. No answer was given here, so it must
not say that one was cut off, which is the other reason for such a compaction.
"""

import json
from pathlib import Path

import pytest
from fake_server import FakeServer, openai_reply
from test_builtin import put
from test_cli import run
from test_compaction_settings import PRICES, counted
from test_retry import refusal

NORMAL = "coding assistant"
SUMMARY = "summarization assistant"
"""The start of the system prompt of a request, by which the server tells requests apart."""
OVERLOADED = json.dumps({"error": {"message": "Overloaded"}})


@pytest.fixture(autouse=True)
def key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_KEY", "local-secret")


def write_settings(server: FakeServer, **more: object) -> None:
    put(
        Path.home() / ".ppi" / "settings.json",
        {
            "defaultProvider": "local",
            "defaultModel": "big",
            "retry": {"baseDelayMs": 20, "maxRetries": 0},
            "providers": {
                "local": {
                    "baseUrl": f"{server.url}/v1",
                    "apiKey": "$LOCAL_KEY",
                    "models": [
                        {"id": "big", "contextWindow": 100_000, "cost": PRICES},
                        # So it says in the settings, but the provider lets fewer through.
                        {"id": "small", "contextWindow": 200_000, "cost": PRICES},
                    ],
                }
            },
            **more,
        },
    )


@pytest.mark.parametrize("how", ["--model", "fallback"])
def test_what_is_said_of_a_request_that_is_sent_again(
    server: FakeServer, how: str
) -> None:
    """`docs/reference/running.md`: "If the provider refuses a request because the
    conversation is too long, or cuts an answer off before the model's own output limit,
    `ppi` compacts it and sends the request again, once."

    The two have to be told apart by what is said: here nothing was cut off.
    """
    is_fallback = how == "fallback"
    more: dict[str, object] = (
        {"extensions": ["builtin:fallback"], "fallbackModels": ["big", "small"]}
        if is_fallback
        else {}
    )
    write_settings(server, **more)
    # One turn, which the server counts as 60,000 tokens.
    server.reply(*counted(openai_reply("Answer Two"), 60_000), to=NORMAL)
    first = run("-p", "Two")
    assert (first.returncode, first.stdout) == (0, "Answer Two\n"), first.stderr
    if is_fallback:
        # The big model is down, so `fallback` switches to the small one.
        server.reply(OVERLOADED, status=529, to=NORMAL)
    # The provider refuses the long request, and `ppi` compacts and sends it again.
    server.reply(
        refusal("prompt is too long: 60100 tokens > 20000 maximum"),
        status=400,
        to=NORMAL,
    )
    # A turn of the user that is cut in two gets a summary of its own.
    server.reply(*openai_reply("The summary"), to=SUMMARY)
    server.reply(*openai_reply("The summary"), to=SUMMARY)
    server.reply(*openai_reply("By the small one"), to=NORMAL)

    result = run(
        *(["-c", "--model", "small"] if not is_fallback else ["-c"]), "-p", "Three"
    )

    assert (result.returncode, result.stdout) == (0, "By the small one\n"), (
        result.stderr
    )
    assert "The conversation is long. Summarizing" in result.stderr
    assert "Sending the request again." in result.stderr
    assert "cut off" not in result.stderr, result.stderr
