"""Images reach the model over each protocol, and nobody is shown their base64."""

import base64
import json
from pathlib import Path
from typing import Any

import pytest
from fake_server import (
    FakeServer,
    anthropic_reply,
    anthropic_tools,
    openai_call,
    openai_reply,
    openai_tools,
    responses_call,
    responses_message,
    responses_reply,
)
from test_builtin import put
from test_builtin import settings as settings_file
from test_cli import PPI, run
from test_interactive import started
from test_resume import answer, call, result, text, user, write
from test_sessions import read_all

from ppi import (
    ExtensionAPI,
    ExtensionContext,
    ImageContent,
    SettingsError,
    TextContent,
    ToolContext,
    ToolResultEvent,
    ToolResultPatch,
    create_agent_session,
    import_session,
    list_sessions,
)

PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9"
    "awAAAABJRU5ErkJggg=="
)
JPEG = base64.b64encode(b"\xff\xd8\xff another one").decode()
URL = f"data:image/png;base64,{PNG}"
OPUS, LUNA = "anthropic/claude-opus-5-6", "openai/gpt-6-luna"
MODELS = [OPUS, LUNA, "local/eyes"]
SEEN: dict[str, dict[str, Any]] = {
    OPUS: {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": PNG},
    },
    LUNA: {"type": "input_image", "detail": "auto", "image_url": URL},
    "local/eyes": {"type": "image_url", "image_url": {"url": URL}},
}
"""The image as each protocol has it."""
NOTE = "image omitted: model does not support images)"


def image(data: str = PNG, kind: str = "image/png") -> ImageContent:
    return {"type": "image", "data": data, "mimeType": kind}


def tools(pi: ExtensionAPI) -> None:
    def add(name: str, *content: object, **more: object) -> None:
        output: Any = {"content": list(content), **more}
        schema = {"type": "object", "properties": {}}
        pi.register_tool(
            lambda arguments, ctx: output, name=name, description="x", parameters=schema
        )

    add("photo", text("A dot"), image())
    add("only", image())
    add("two", image(), image(JPEG, "image/jpeg"), text("Both"))
    add("failed", text("No"), image(), isError=True)
    add("blank", text(" "), image())
    add("plain", text("Just text"))
    add("no_data", {"type": "image", "mimeType": "image/png"})
    add("no_base64", image("data:image/png;base64,AAAA"))
    add("no_image", image(kind="text/plain"))
    add("huge", text("Big"), image("A" * 4_000_000))


def settings(server: FakeServer) -> dict[str, Any]:
    address = {"baseUrl": f"{server.url}/v1"}
    models = [{"id": "eyes", "input": ["text", "image"]}, {"id": "blind"}]
    return {"providers": {"openai": address, "local": {**address, "models": models}}}


@pytest.fixture
def options(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-key")
    return {"settings": settings(server), "extensions": [tools]}


def script(server: FakeServer, model: str, *names: str) -> None:
    """The model calls these tools in one answer, and says something in the next."""
    if model.startswith("anthropic/"):
        server.reply(*anthropic_tools(*((name, {}) for name in names)))
    elif model == LUNA:
        calls = [
            responses_call(f"fc_{i}", f"call_{i}", name, "{}")
            for i, name in enumerate(names)
        ]
        server.reply(*responses_reply(*calls))
    else:
        calls = [
            openai_call(name, "{}", index=i, id=f"call_{i}")
            for i, name in enumerate(names)
        ]
        server.reply(*openai_tools(calls))
    say(server, model)


def say(server: FakeServer, model: str) -> None:
    if model.startswith("anthropic/"):
        server.reply(*anthropic_reply("Seen"))
    elif model == LUNA:
        number = len(server.requests)
        server.reply(*responses_reply(responses_message(f"msg_{number}", "Seen")))
    else:
        server.reply(*openai_reply("Seen"))


async def sent(
    server: FakeServer, options: dict[str, Any], model: str, *names: str
) -> list[Any]:
    """What the model gets after its calls of these tools, from their results on."""
    script(server, model, *names)
    async with await create_agent_session(model=model, **options) as session:
        await session.prompt("Go")
    body = server.requests[-1].body
    if model == LUNA:
        return [i for i in body["input"] if i.get("type") == "function_call_output"]
    messages = body["messages"]
    return messages[-1]["content"] if model == OPUS else messages[3:]


@pytest.mark.parametrize("model", MODELS)
async def test_image_of_a_tool_is_sent_and_saved_once(
    server: FakeServer, options: dict[str, Any], model: str
) -> None:
    script(server, model, "photo")
    async with await create_agent_session(model=model, **options) as session:
        await session.prompt("Go")
        assert session.session_file
    raw = server.requests[-1].raw.decode()
    assert raw.count(PNG) == 1
    assert json.dumps(SEEN[model])[1:-1] in raw
    saved = session.session_file.read_text(encoding="utf-8")
    assert saved.count(PNG) == 1
    (message,) = [
        entry["message"]
        for entry in read_all(session.session_file)
        if entry.get("message", {}).get("role") == "toolResult"
    ]
    assert message["content"] == [text("A dot"), image()]

    # Continued, the session sends the same messages again.
    say(server, model)
    async with await create_agent_session(
        session_file=session.session_file, **options
    ) as session:
        await session.prompt("More")
    name = "input" if model == LUNA else "messages"
    before, after = (request.body[name] for request in server.requests[-2:])
    assert after[: len(before)] == before


async def test_results_of_one_turn_in_anthropic_messages(
    server: FakeServer, options: dict[str, Any]
) -> None:
    names = ("photo", "only", "two", "failed", "blank", "plain")
    *results, caption, picture = await sent(server, options, OPUS, *names)
    see = text("(see attached image)")
    png = SEEN[OPUS]
    jpeg = {"type": "base64", "media_type": "image/jpeg", "data": JPEG}
    assert [result["content"] for result in results] == [
        [text("A dot"), png],
        [see, png],
        [png, {"type": "image", "source": jpeg}, text("Both")],
        "No\n(image attached after the tool results)",
        [see, png],
        "Just text",
    ]
    assert [r["is_error"] for r in results] == [False] * 3 + [True] + [False] * 2
    # The API refuses an error result with an image in it.
    assert caption == text(
        "Images from the error result of tool call toolu_3 (failed):"
    )
    assert picture == png


async def test_results_of_one_turn_in_chat_completions(
    server: FakeServer, options: dict[str, Any]
) -> None:
    names = ("photo", "only", "two", "failed", "blank", "plain")
    *results, images = await sent(server, options, "local/eyes", *names)
    assert [result["role"] for result in results] == ["tool"] * 6
    see = "(see attached image)"
    assert [result["content"] for result in results] == [
        *("A dot", see, "Both", "No", see, "Just text")
    ]
    png = SEEN["local/eyes"]
    jpeg = {"url": f"data:image/jpeg;base64,{JPEG}"}
    assert images == {
        "role": "user",
        "content": [
            text("Attached image(s) from tool result:"),
            *(png, png, png, {"type": "image_url", "image_url": jpeg}, png, png),
        ],
    }


async def test_results_of_one_turn_in_responses(
    server: FakeServer, options: dict[str, Any]
) -> None:
    names = ("photo", "only", "two", "failed", "blank", "plain")
    results = await sent(server, options, LUNA, *names)
    png = SEEN[LUNA]
    jpeg = {**png, "image_url": f"data:image/jpeg;base64,{JPEG}"}

    def said(words: str) -> dict[str, str]:
        return {"type": "input_text", "text": words}

    assert [result["output"] for result in results] == [
        [said("A dot"), png],
        [png],
        [said("Both"), png, jpeg],
        [said("No"), png],
        [png],
        "Just text",
    ]


@pytest.mark.parametrize("name", ["no_data", "no_base64", "no_image"])
async def test_tool_with_a_broken_image_fails(
    server: FakeServer, options: dict[str, Any], name: str
) -> None:
    (failed,) = await sent(server, options, OPUS, name)
    assert failed["is_error"]
    where = "mimeType" if name == "no_image" else "data"
    assert f"content.0.image.{where}: " in failed["content"]


async def test_a_blind_model_gets_a_note_until_another_one_is_chosen(
    server: FakeServer, options: dict[str, Any]
) -> None:
    script(server, "local/blind", "photo", "only", "two")
    async with await create_agent_session(model="local/blind", **options) as session:
        await session.prompt("Go")
        assert PNG not in server.requests[-1].raw.decode()
        results = server.requests[-1].body["messages"][3:]
        note = f"(tool {NOTE}"
        assert [result["content"] for result in results] == [
            *(f"A dot\n{note}", note, f"{note}\nBoth")
        ]
        session.set_model("local/eyes")
        say(server, "local/eyes")
        await session.prompt("And now?")
        assert server.requests[-1].raw.decode().count(PNG) == 3
        session.set_model("local/blind")
        say(server, "local/blind")
        await session.prompt("And now?")
        assert PNG not in server.requests[-1].raw.decode()


@pytest.mark.parametrize("model", [*MODELS, "local/blind"])
async def test_session_of_pi_with_an_image_of_the_user(
    server: FakeServer, options: dict[str, Any], tmp_path: Path, model: str
) -> None:
    broken = {"type": "image", "data": "AAAA"}
    source = write(tmp_path / "pi.jsonl", user([text("Look"), image(), broken]))
    say(server, model)
    async with await create_agent_session(
        model=model, session_file=import_session(source), **options
    ) as session:
        await session.prompt("Go on")
    body = server.requests[-1].body
    first = [m for m in body.get("messages") or body["input"] if m["role"] == "user"][0]
    kind = "input_text" if model == LUNA else "text"
    seen = SEEN.get(model, {"type": kind, "text": f"({NOTE}"})
    unreadable = "(image omitted: it cannot be read)"
    assert first["content"] == [
        {"type": kind, "text": "Look"},
        seen,
        {"type": kind, "text": unreadable},
    ]


async def test_an_image_alone_is_the_first_word_of_the_user(
    server: FakeServer, tmp_path: Path
) -> None:
    source = write(tmp_path / "pi.jsonl", user([image()]), answer(text("Nice")))
    say(server, OPUS)
    async with await create_agent_session(
        session_file=import_session(source)
    ) as session:
        await session.prompt("Go on")
    first = server.requests[-1].body["messages"][0]
    assert first == {"role": "user", "content": [SEEN[OPUS]]}


@pytest.mark.parametrize("model", MODELS)
async def test_extension_asks_a_model_about_an_image(
    server: FakeServer, options: dict[str, Any], model: str
) -> None:
    def looking(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def look(ctx: ToolContext) -> str:
            """Ask another model."""
            words: TextContent = {"type": "text", "text": "What?"}
            reply = await ctx.models.complete(
                model,
                [{"role": "user", "content": [words, image()], "timestamp": 1}],
            )
            return reply["stopReason"]

    server.reply(*anthropic_tools(("look", {})))
    say(server, model)
    say(server, OPUS)
    options["extensions"] = [looking]
    async with await create_agent_session(model=OPUS, **options) as session:
        await session.prompt("Go")
    body = server.requests[1].body
    content = (body.get("messages") or body["input"])[-1]["content"]
    assert content[0]["text"] == "What?"
    assert content[1:] == [SEEN[model]]


async def test_handlers_can_give_an_image(
    server: FakeServer, options: dict[str, Any]
) -> None:
    def giving(pi: ExtensionAPI) -> None:
        @pi.on("tool_result")
        def _(event: ToolResultEvent, ctx: object) -> ToolResultPatch:
            return {"content": [*event["content"], image()]}

        @pi.on("before_agent_start")
        def _(event: object, ctx: object) -> Any:
            content = [text("See"), image()]
            return {"message": {"customType": "x", "content": content, "display": True}}

    options["extensions"] = [tools, giving]
    (block,) = await sent(server, options, OPUS, "plain")
    assert block["content"] == [text("Just text"), SEEN[OPUS]]
    first = server.requests[-1].body["messages"][:2]
    assert first[1]["content"] == [text("See"), SEEN[OPUS]]


async def test_size_of_an_image_is_not_that_of_its_base64(
    server: FakeServer, options: dict[str, Any]
) -> None:
    sizes = []
    for name in ("plain", "huge"):
        script(server, OPUS, name)
        async with await create_agent_session(model=OPUS, **options) as session:
            events: list[str] = []
            session.subscribe(lambda event, to=events: to.append(event["type"]))
            tokens: list[int] = []
            session.subscribe(
                lambda event, of=session, to=tokens: (
                    to.append(of.context_usage["tokens"] or 0)
                    if event["type"] == "turn_end" and event["toolResults"]
                    else None
                )
            )
            await session.prompt("Go")
            assert "compaction_start" not in events
            sizes += tokens
        assert server.requests[-1].body["max_tokens"] == 128_000
    assert 1_190 <= sizes[1] - sizes[0] <= 1_210


async def test_summary_is_made_without_base64(
    server: FakeServer, options: dict[str, Any], tmp_path: Path
) -> None:
    source = write(
        tmp_path / "pi.jsonl",
        user([text("Look"), image()]),
        answer(call("t1"), stop="toolUse"),
        result("t1", text("Dot"), image()),
        answer(text("Nice")),
        user("More"),
        answer(text("Yes")),
    )
    options["settings"]["compaction"] = {"keepRecentTokens": 1}
    server.reply(*anthropic_reply("Summary"))
    server.reply(*anthropic_reply("Summary"))
    async with await create_agent_session(
        session_file=import_session(source), **options
    ) as session:
        await session.compact()
    asked = server.requests[0].raw.decode()
    assert "[User]: Look" in asked
    assert "[Tool result]: Dot" in asked
    assert not any(PNG in request.raw.decode() for request in server.requests)


@pytest.mark.parametrize(
    "value", ["image", ["image"], ["text", "video"], [], ["text", "text"], None]
)
async def test_wrong_input_of_a_model_names_the_entry(value: object) -> None:
    models = {"models": [{"id": "m", "input": value}], "baseUrl": "http://localhost"}
    with pytest.raises(SettingsError, match="providers.local.models m: input must be"):
        await create_agent_session(settings={"providers": {"local": models}})


async def test_input_of_models(server: FakeServer) -> None:
    def adding(pi: ExtensionAPI) -> None:
        models = [{"id": "a", "input": ["text", "image"]}, {"id": "b"}]
        address = f"{server.url}/v1"
        pi.register_provider("acme", {"baseUrl": address, "models": models})

    given = settings(server)
    changed = {"id": "claude-haiku-5-5", "input": ["text"]}
    given["providers"]["anthropic"] = {
        "models": [changed, {"id": "claude-sonnet-5-6", "maxTokens": 5}]
    }
    both, only = ("text", "image"), ("text",)
    expected = {
        **{OPUS: both, LUNA: both, "anthropic/claude-sonnet-5-6": both},
        **{"anthropic/claude-haiku-5-5": only, "anthropic/new": only},
        **{"local/eyes": both, "local/blind": only, "local/new": only},
        **{"acme/a": both, "acme/b": only},
    }
    found: dict[str, tuple[str, ...]] = {}

    def finding(pi: ExtensionAPI) -> None:
        @pi.on("session_start")
        def _(event: object, ctx: ExtensionContext) -> None:
            found.update({name: ctx.models.find(name).input for name in expected})

    async with await create_agent_session(settings=given, extensions=[adding, finding]):
        assert found == expected


def test_print_mode_and_the_lists_show_no_base64(
    server: FakeServer, tmp_path: Path
) -> None:
    source = write(tmp_path / "pi.jsonl", user([image()]), answer(text("Nice")))
    import_session(source)
    (info,) = list_sessions()
    assert list(info.user_messages.values()) == ["[image: image/png]"]
    put(settings_file(), {"extensions": ["builtin:trace"]})
    listed = run("-p", "/trace")
    assert "[image: image/png]" in listed.stderr
    server.reply(*anthropic_reply("Hello"))
    said = run("-p", "--continue", "Go on")
    assert said.stdout == "Hello\n", said.stderr
    assert PNG not in listed.stdout + listed.stderr + said.stderr


def test_terminal_says_that_there_is_an_image(
    tmp_path: Path,
) -> None:
    source = write(
        tmp_path / "pi.jsonl",
        user([text("Look"), image()]),
        answer(call("t1"), stop="toolUse"),
        result("t1", text("Dot"), image(JPEG, "image/jpeg")),
        {
            "type": "custom_message",
            "customType": "note",
            "content": [image(kind="image/webp")],
            "display": True,
        },
        answer(text("Nice")),
    )
    import_session(source)
    with started(PPI, "-c") as window:
        shown = window.wait("Nice")
    for kind in ("png", "jpeg", "webp"):
        assert f"[image: image/{kind}]" in shown
    assert PNG[:20] not in shown
    assert JPEG[:20] not in shown
