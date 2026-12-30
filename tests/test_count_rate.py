"""Compaction keeps about `keepRecentTokens` by the provider's own count (#94).

Four characters are about one token of English, but two of many other languages. The
sizes in `prepare` are scaled by the rate that the usage of the conversation shows.
"""

import base64
import json
from pathlib import Path
from typing import Any, cast

import pytest
from fake_server import (
    FakeServer,
    Reply,
    openai_call,
    openai_reply,
    openai_tools,
)
from test_compaction import opened, stored
from test_resume import text, user, write
from test_retry import refusal

from ppi import (
    AgentEvent,
    ExtensionAPI,
    SessionBeforeCompactEvent,
    import_session,
)
from ppi._compaction import count_rate
from ppi._session_file import Entry
from ppi._types import AgentMessage

VIETNAMESE = (
    "Biên bản họp tổ dân phố số 7: bà Lụa đề nghị sửa đèn ngõ 12, chi phí dự kiến "
    "3.450.000 đồng, xong trước ngày 21/04. Ông Bách nhận mua 18 bóng đèn, mã BD-0417, "
    "và gửi lại hóa đơn cho tổ trưởng.\n"
) * 10
"""About 1,900 characters: 965 tokens for a provider that needs two characters each."""
ENGLISH = (
    "The minutes of the meeting of the neighbourhood group say that the lamp at the "
    "gate was fixed on the 21st of April, and that the invoice was sent to the leader.\n"
) * 27
"""About 4,300 characters: about 1,000 estimated tokens, 990 for a provider at 4.4."""
PRICES = {"input": 1, "output": 1, "cacheRead": 0, "cacheWrite": 0}
SYSTEM = 3_000
"""What the provider counts for the system prompt and the tools, which the fixture
leaves out of the text it measures. It is the same in every request."""
SMALL = {"api": "openai-completions", "provider": "proxy", "model": "small"}


# The rate itself.


def said(
    prompts: list[int] | None,
    *,
    per: float = 2,
    chars: int = 4_000,
    models: list[str] | None = None,
    outputs: int | list[int] = 200,
    images: list[int] | None = None,
) -> list[tuple[Entry, list[AgentMessage]]]:
    """A conversation of turns whose messages are `chars` characters long, as `prepare`
    sees it. The provider counts each message at `per` characters per token, so that
    is the growth from one answer to the next, unless `prompts` is given."""
    outputs = (
        [outputs] * (len(prompts or models or images or [1] * 12))
        if isinstance(outputs, int)
        else outputs
    )
    turns = len(outputs)
    images = images or [0] * turns
    found: list[tuple[Entry, list[AgentMessage]]] = []
    counted = 0
    for number in range(turns):
        model = models[number] if models else "m"
        content: list[dict[str, Any]] = [{"type": "text", "text": "x" * chars}]
        if images[number]:
            content.append({"type": "image", "data": "", "mimeType": "image/png"})
        found.append(
            (
                {"id": f"u{number}", "type": "message"},
                [
                    cast(
                        AgentMessage,
                        {"role": "user", "content": content, "timestamp": 0},
                    )
                ],
            )
        )
        counted += round(chars / per) + images[number]
        prompt = prompts[number] if prompts else counted
        answer = {
            "role": "assistant",
            "content": [{"type": "text", "text": "x" * chars}],
            "api": "openai-completions",
            "provider": "x",
            "model": model,
            "stopReason": "stop",
            "timestamp": 0,
            "usage": usage(prompt, outputs[number]),
        }
        found.append(
            ({"id": f"a{number}", "type": "message"}, [cast(AgentMessage, answer)])
        )
        counted += round(chars / per)
    return found


def usage(prompt: int, output: int = 200) -> dict[str, Any]:
    return {
        "input": prompt,
        "output": output,
        "cacheRead": 0,
        "cacheWrite": 0,
        "totalTokens": prompt + output,
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0},
    }


def image(*sides: int) -> dict[str, Any]:
    return {
        "type": "image",
        "mimeType": "image/png",
        "data": base64.b64encode(
            b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"
            + b"".join(side.to_bytes(4, "big") for side in sides)
        ).decode(),
    }


TURNS = [200] * 12


def test_text_that_needs_two_characters_per_token_counts_twice() -> None:
    # 4,000 characters are 1,000 tokens to ppi and 2,000 to the provider.
    assert count_rate(said(None, per=2)) == 2.0


def test_what_is_added_to_every_count_falls_out_of_the_difference() -> None:
    prompts = [30_000 + 4_000 * number for number in range(1, 13)]
    assert count_rate(said(prompts)) == 2.0


def test_output_that_is_not_sent_again_does_not_count() -> None:
    outputs = [200 * number for number in range(1, 13)]
    assert count_rate(said(None, per=2, outputs=outputs)) == 2.0


def test_english_keeps_what_it_keeps_today() -> None:
    # 4.4 characters per token: the provider counts less than ppi estimates.
    assert count_rate(said(None, per=4.4)) == 1.0


def test_without_usage_or_with_too_little_between_them_there_is_no_rate() -> None:
    assert count_rate(said([0] * 12)) == 1.0
    assert count_rate(said([2_000, 4_000], outputs=[200] * 2)) == 1.0
    # Between two answers there are 2,000 estimated tokens, between three there are
    # 4,000, and 500-character messages give too little to say anything.
    assert count_rate(said([4_000, 8_000], outputs=[200] * 2)) == 2.0
    assert count_rate(said([500, 1_000, 1_500], chars=1_000, outputs=[200] * 3)) == 1.0


def test_a_usage_that_cannot_be_the_count_of_its_turn_is_no_usage() -> None:
    # A turn of 1,000 estimated tokens cannot have been counted as one token. With the
    # row of the later answers alone, the growth is 2,000 per 1,000.
    assert count_rate(said([1, 1, 1, 7_000, 11_000, 15_000])) == 2.0
    # Half of the estimate is still possible: a provider may count less than ppi does.
    assert count_rate(said([500, 4_500, 8_500])) == 2.0


def test_one_odd_count_cannot_make_the_rate_above_four() -> None:
    assert count_rate(said([4_000, 8_000, 12_000, 996_000])) == 4.0


def test_a_model_that_is_changed_ends_the_row() -> None:
    # The first model counts 2,000 for a turn and the second 1,100, which is a tenth
    # more than ppi estimates: the whole row would seem to grow by 2.
    models = ["m"] * 6 + ["other"] * 6
    prompts = [4_000 * number for number in range(1, 7)] + [
        24_000 + 2_200 * number for number in range(1, 7)
    ]
    assert count_rate(said(prompts, models=models)) == 1.1
    # The other way round, only what the second model counted is believed.
    models = ["other"] * 6 + ["m"] * 6
    prompts = [2_200 * number for number in range(1, 7)] + [
        13_200 + 4_000 * number for number in range(1, 7)
    ]
    assert count_rate(said(prompts, models=models)) == 2.0


def test_a_context_that_shrank_is_not_mistaken_for_growth() -> None:
    # Between the third and the fourth answer, 14,000 tokens left the context.
    prompts = [4_000, 8_000, 12_000, 2_000, 6_000, 10_000]
    assert count_rate(said(prompts)) == 1.0
    # A smaller loss only lowers the rate, never raises it.
    prompts = [4_000, 8_000, 12_000, 10_000, 14_000, 18_000]
    assert 1.0 <= count_rate(said(prompts)) < 2.0


def test_images_count_by_their_own_estimate_on_both_sides() -> None:
    # Each image is 1,200 tokens to ppi. The provider counts them the same, and the
    # text at two characters per token.
    found = said(None, per=2, images=[0, 1200] * 6)
    for _, messages in found:
        for block in cast(list[dict[str, Any]], messages[0]["content"]):
            if block["type"] == "image":
                block.update(image(2_000, 2_000))
    assert count_rate(found) == 2.0
    # Counted at half, the images make the text seem cheaper than it is: not 2.
    found = said(None, per=2, images=[0, 600] * 6)
    for _, messages in found:
        for block in cast(list[dict[str, Any]], messages[0]["content"]):
            if block["type"] == "image":
                block.update(image(2_000, 2_000))
    assert count_rate(found) < 2.0


# Through the SDK, with a server whose usage follows the text it got.


def measured(body: dict[str, Any]) -> int:
    """The text of the messages of a request of the chat API, each image at 2,400
    characters: what the provider counts follows the messages alone."""
    total = 0
    for message in body["messages"]:
        if message["role"] == "system" or message["content"] is None:
            continue
        content = message["content"]
        if isinstance(content, str):
            total += len(content)
        else:
            for block in content:
                if block.get("type") in ("image", "image_url"):
                    total += 2 * 1_200
                else:
                    total += len(block.get("text", ""))
    return total


def follows(
    server: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
    chars: float | dict[str, float] = 2,
    added: int = 0,
) -> None:
    """The server's usage follows the text of the request: one token per `chars`, by
    model if a dict. `added` is what a hidden prompt adds to every count."""
    original = server._next_reply

    def next_reply(body: dict[str, Any]) -> Reply:
        reply = original(body)
        per = chars.get(body["model"], 4) if isinstance(chars, dict) else chars
        prompt = int(measured(body) / per) + SYSTEM + added
        return Reply(
            tuple(
                part.replace(
                    '"prompt_tokens": 1000', f'"prompt_tokens": {prompt}'
                ).replace('"total_tokens": 1200', f'"total_tokens": {prompt + 200}')
                if isinstance(part, str)
                else part
                for part in reply.parts
            ),
            reply.status,
            reply.content_type,
            reply.to,
        )

    monkeypatch.setattr(server, "_next_reply", next_reply)


def settings_for(server: FakeServer) -> dict[str, Any]:
    models = [
        {
            "id": name,
            "contextWindow": 64_000,
            "cost": PRICES,
            "input": ["text", "image"],
        }
        for name in ("small", "other")
    ]
    return {
        "providers": {
            "proxy": {
                "baseUrl": f"{server.url}/v1",
                "apiKey": "$PROXY_KEY",
                "models": models,
            }
        }
    }


@pytest.fixture(autouse=True)
def key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROXY_KEY", "fake")


def long_session(
    path: Path,
    *,
    turns: int = 24,
    content: str = VIETNAMESE,
    chars: float | dict[str, float] = 2,
    models: list[str] | None = None,
    added: int = 0,
    usage_: bool = True,
    image: bool = False,
) -> Path:
    """A session of turns with one text, counted by the provider as it would."""
    entries: list[dict[str, Any]] = []
    texts: list[str] = []
    images = 0
    for number in range(turns):
        model = models[number] if models else "small"
        per = chars.get(model, 4) if isinstance(chars, dict) else chars
        blocks: list[dict[str, Any]] = [text(content)]
        if image and number == turns - 1:
            blocks.append(
                {
                    "type": "image",
                    "mimeType": "image/png",
                    "data": base64.b64encode(
                        b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"
                        + (2_000).to_bytes(4, "big") * 2
                    ).decode(),
                }
            )
        entries.append(user(blocks))
        texts.append(content)
        images += 1_200 if image and number == turns - 1 else 0
        # What the model that answers counts in everything sent so far.
        counted = round(sum(map(len, texts)) / per) + images + SYSTEM
        texts.append(content)
        entries.append(
            {
                "type": "message",
                "message": {
                    "role": "assistant",
                    "content": [text(content)],
                    **SMALL,
                    "model": model,
                    "usage": usage(counted + added) if usage_ else zero(),
                    "stopReason": "stop",
                    "timestamp": 1,
                },
            }
        )
    return import_session(write(path, *entries))


def zero() -> dict[str, Any]:
    return {
        "input": 0,
        "output": 0,
        "cacheRead": 0,
        "cacheWrite": 0,
        "totalTokens": 0,
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0},
    }


async def compaction_of(
    path: Path,
    server: FakeServer,
    settings: dict[str, Any],
    events: list[AgentEvent] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], Any]:
    """The session that compacts by itself, with its compaction entry and the session."""
    server._replies.clear()
    for answer in ("Summary", "Turn", "Again", "Again", "Again"):
        server.reply(*openai_reply(answer))
    async with await opened(path, settings=settings) as session:
        assert session.session_file
        file = session.session_file
        if events is not None:
            session.subscribe(events.append)
        await session.prompt("Go on")
    lines = [json.loads(line) for line in file.read_text().splitlines()]
    found = [entry for entry in lines if entry["type"] == "compaction"]
    assert len(found) == 1, [entry["type"] for entry in lines[-6:]]
    return found[0], lines, session


def kept(lines: list[dict[str, Any]], entry: dict[str, Any], per: float) -> int:
    """What the provider counts in the entries from the first kept one on."""
    ids = [line["id"] for line in lines if "id" in line]
    first = set(ids[ids.index(entry["firstKeptEntryId"]) :])
    return sum(
        int(len(block["text"]) / per)
        for line in lines
        if line["type"] == "message" and line["id"] in first
        for block in line["message"]["content"]
        if block.get("type") == "text"
    )


async def test_text_of_two_characters_per_token_keeps_20000_by_the_providers_count(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    follows(server, monkeypatch)
    entry, lines, _ = await compaction_of(
        long_session(tmp_path / "long.jsonl"), server, settings_for(server)
    )
    assert 19_000 <= kept(lines, entry, 2) <= 21_000
    # 24 turns of 965 tokens each: thirteen of them are kept, not 21.
    assert entry["firstKeptEntryId"] == "e28"
    assert entry["tokensBefore"] > 47_616


async def test_what_is_added_to_every_count_keeps_the_same_part(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    follows(server, monkeypatch, added=30_000)
    entry, lines, _ = await compaction_of(
        long_session(tmp_path / "long.jsonl", added=30_000),
        server,
        settings_for(server),
    )
    assert entry["firstKeptEntryId"] == "e28"
    assert 19_000 <= kept(lines, entry, 2) <= 21_000


async def test_english_and_a_session_without_usage_keep_what_they_keep_today(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    follows(server, monkeypatch, chars=4.4)
    entry, lines, _ = await compaction_of(
        long_session(tmp_path / "english.jsonl", content=ENGLISH, chars=4.4),
        server,
        settings_for(server),
    )
    # The last 20,000 estimated tokens: about twenty messages of 1,000 and "Go on".
    assert entry["firstKeptEntryId"] == "e30"
    # Without any usage, the same part.
    entry, lines, _ = await compaction_of(
        long_session(tmp_path / "nousage.jsonl", content=ENGLISH, usage_=False),
        server,
        settings_for(server),
    )
    assert entry["firstKeptEntryId"] == "e30"


BEFORE: list[SessionBeforeCompactEvent] = []


def sees(pi: ExtensionAPI) -> None:
    """An extension that is told what a compaction is about to summarize."""
    pi.on("session_before_compact")(lambda event, ctx: BEFORE.append(event))


async def overflow_of(
    path: Path, server: FakeServer, settings: dict[str, Any]
) -> SessionBeforeCompactEvent:
    """What was prepared when the session overflows on its second prompt."""
    BEFORE.clear()
    server._replies.clear()
    # The answer, the refusal, the two requests of a summary, and the answer again.
    server.reply(*openai_reply("Hello"))
    server.reply(refusal("prompt is too long: 9 tokens > 8 maximum"), status=400)
    for answer in ("Summary", "Turn", "Again"):
        server.reply(*openai_reply(answer))
    async with await opened(path, settings=settings, extensions=[sees]) as session:
        await session.prompt("Hi")
        await session.prompt("More")
        assert session.messages[-1].get("stopReason") == "stop"
    reasons = [event["reason"] for event in BEFORE]
    assert reasons == ["overflow"]
    return BEFORE[0]


async def test_after_an_overflow_the_conversation_gets_shorter_by_the_providers_count(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    follows(server, monkeypatch)
    event = await overflow_of(
        long_session(tmp_path / "overflow.jsonl", turns=10),
        server,
        settings_for(server),
    )
    preparation = event["preparation"]
    # Half of what the provider counts: ten turns of 965 tokens, not half of 4,830.
    assert abs(preparation["settings"]["keepRecentTokens"] - 9_650) <= 100
    assert preparation["firstKeptEntryId"] == "e12"


async def test_an_image_counts_by_its_own_estimate(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    follows(server, monkeypatch)
    event = await overflow_of(
        long_session(tmp_path / "image.jsonl", turns=10, image=True),
        server,
        settings_for(server),
    )
    # Half of the conversation is kept. The image is 1,200 tokens to ppi and to the
    # provider, so it is not doubled: ten turns of 965 tokens and the image, halved.
    keep = event["preparation"]["settings"]["keepRecentTokens"]
    assert abs(keep - (10 * 2 * 965 + 1_200) // 2) <= 30


async def test_tool_results_that_the_model_has_not_seen_are_kept(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    follows(server, monkeypatch)
    huge = VIETNAMESE.replace("\n", " ") * 20
    BEFORE.clear()

    def extension(pi: ExtensionAPI) -> None:
        async def look(path: str) -> Any:
            """Look."""
            return {"content": [text(huge)]}

        pi.register_tool(look)
        sees(pi)

    server.reply(*openai_tools([openai_call("look", '{"path": "x"}')]))
    server.reply(*openai_reply("The past"))
    server.reply(*openai_reply("This turn"))
    path = long_session(tmp_path / "unseen.jsonl", turns=20)
    async with await opened(
        path, settings=settings_for(server), extensions=[extension]
    ) as session:
        await session.prompt("Look at it")
        entries = {entry["id"]: entry for entry in stored(session)}
    assert [event["reason"] for event in BEFORE] == ["threshold"]
    first = BEFORE[0]["preparation"]
    # The cut does not separate the call from the result the model has yet to see.
    ids = list(entries)
    call = next(
        id_
        for id_, entry in entries.items()
        if entry.get("message", {}).get("stopReason") == "toolUse"
    )
    assert ids.index(first["firstKeptEntryId"]) <= ids.index(call)
    sent = json.dumps(server.requests[-1].body, ensure_ascii=False)
    assert huge[:2_000] in sent
    # What came before is summarized, so the context did get shorter.
    assert "The past" in sent
    assert len(server.requests[-1].body["messages"]) < 30


async def test_a_model_changed_in_the_middle_gives_no_wrong_rate(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    follows(server, monkeypatch, chars={"small": 4.4, "other": 2})
    entry, lines, _ = await compaction_of(
        long_session(
            tmp_path / "changed.jsonl",
            models=["small"] * 12 + ["other"] * 12,
            chars={"small": 4.4, "other": 2},
        ),
        server,
        settings_for(server),
    )
    # Only what the last model counted is believed: two characters per token.
    assert 19_000 <= kept(lines, entry, 2) <= 21_000


async def test_a_context_that_shrank_between_two_answers_keeps_at_least_what_is_asked(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    follows(server, monkeypatch, added=-1_500)
    path = long_session(tmp_path / "shrank.jsonl")
    lines = path.read_text().splitlines()
    entries = [json.loads(line) for line in lines]
    # From the tenth answer on, the context has 1,500 tokens less than before, in the
    # file and in what the server counts from now on.
    for entry in entries:
        if entry["type"] == "message" and int(entry["id"][1:]) >= 20:
            if entry["message"]["role"] == "assistant":
                spent = entry["message"]["usage"]
                entry["message"]["usage"] = usage(spent["input"] - 1_500)
    path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries))
    entry, lines, _ = await compaction_of(path, server, settings_for(server))
    # The rate is lower, so more than 20,000 is kept, and never less.
    assert 20_500 <= kept(lines, entry, 2) <= 30_000
