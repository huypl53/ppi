"""`prompt(text, images=[...])` sends the images with the text, as pi does."""

from pathlib import Path
from typing import Any, Literal

import pytest
from fake_server import (
    FakeServer,
    anthropic_reply,
    anthropic_tools,
)
from test_builtin import put
from test_builtin import settings as settings_file
from test_cli import PPI, run
from test_compaction import TOO_LONG, history
from test_images import JPEG, MODELS, NOTE, OPUS, PNG, SEEN, image, say, settings
from test_interactive import started
from test_queue import Asking
from test_resume import answer, text, user, write
from test_sessions import read_all

from ppi import (
    AgentSession,
    CommandContext,
    ExtensionAPI,
    ExtensionContext,
    ExtensionError,
    InputDecision,
    InputEvent,
    MessageEnd,
    MessageReplacement,
    TextContent,
    ToolContext,
    create_agent_session,
    import_session,
)

LUNA = "openai/gpt-6-luna"
BLIND, EYES = "local/blind", "local/eyes"


@pytest.fixture
def options(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-key")
    return {"settings": settings(server), "extensions": []}


def file(session: AgentSession) -> Path:
    """The file of a session after its first prompt."""
    assert session.session_file
    return session.session_file


def read(path: Path) -> list[dict[str, Any]]:
    return read_all(path)


def users(path: Path) -> list[dict[str, Any]]:
    """The messages of the user in a session file."""
    return [
        entry["message"]
        for entry in read(path)
        if entry.get("message", {}).get("role") == "user"
    ]


def asked(server: FakeServer, model: str, number: int = -1) -> list[Any]:
    """The messages of the user in one request, as the protocol has them."""
    body = server.requests[number].body
    return [
        m for m in body["input" if model == LUNA else "messages"] if m["role"] == "user"
    ]


def _typed(item: Any) -> str:
    return "".join(b["text"] for b in item.message["content"] if b["type"] == "text")


def said(model: str, words: str) -> dict[str, str]:
    return {"type": "input_text" if model == LUNA else "text", "text": words}


def seen_jpeg(model: str) -> dict[str, Any]:
    url = f"data:image/jpeg;base64,{JPEG}"
    if model == OPUS:
        return {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": JPEG},
        }
    return {**SEEN[model], "image_url": url if model == LUNA else {"url": url}}


# 1. A child session with no tools: one prompt, one request, the image and the answer.


@pytest.mark.parametrize("model", [*MODELS, BLIND])
async def test_a_child_session_without_tools_gets_the_image(
    server: FakeServer, options: dict[str, Any], tmp_path: Path, model: str
) -> None:
    seen: list[str] = []
    files: list[Path] = []
    where = str(tmp_path / "children")

    def looking(pi: ExtensionAPI) -> None:
        @pi.register_tool
        async def look(ctx: ToolContext) -> str:
            """Let a child session look."""
            child = await pi.create_child_session(
                tools=[], model=model, session_dir=where
            )
            async with child:
                await child.prompt("What number is this?", images=[image()])
                seen.append(child.last_assistant_text or "")
                assert child.session_file
                files.append(child.session_file)
            return "done"

    server.reply(*anthropic_tools(("look", {})))
    say(server, model)
    say(server, OPUS)
    options["extensions"] = [looking]
    async with await create_agent_session(model=OPUS, **options) as session:
        await session.prompt("Go")
    assert seen == ["Seen"]
    assert len(server.requests) == 3
    body = server.requests[1].body
    assert body.get("tools") in (None, [])
    (request,) = asked(server, model, 1)
    block = SEEN.get(model) or said(model, f"({NOTE}")
    assert request["content"] == [said(model, "What number is this?"), block]
    assert server.requests[1].raw.decode().count(PNG) == (0 if model == BLIND else 1)
    (saved,) = users(files[0])
    assert saved["content"] == [text("What number is this?"), image()]


# 2. A second prompt without images: the request holds the first image, question and answer.


@pytest.mark.parametrize("model", MODELS)
async def test_a_later_prompt_still_sends_the_image(
    server: FakeServer, options: dict[str, Any], model: str
) -> None:
    say(server, model)
    say(server, model)
    async with await create_agent_session(model=model, **options) as session:
        await session.prompt("What number is this?", images=[image()])
        await session.prompt("And in words?")
        assert session.session_file
    assert len(server.requests) == 2
    name = "input" if model == LUNA else "messages"
    first, second = (request.body[name] for request in server.requests)
    assert second[: len(first)] == first
    assert server.requests[1].raw.decode().count(PNG) == 1
    assert [m["content"] for m in users(session.session_file)] == [
        [text("What number is this?"), image()],
        [text("And in words?")],
    ]


@pytest.mark.parametrize("model", MODELS)
async def test_two_images_keep_their_order_and_types(
    server: FakeServer, options: dict[str, Any], model: str
) -> None:
    say(server, model)
    async with await create_agent_session(model=model, **options) as session:
        await session.prompt("Both", images=[image(JPEG, "image/jpeg"), image()])
        assert session.session_file
    (request,) = asked(server, model)
    assert request["content"] == [said(model, "Both"), seen_jpeg(model), SEEN[model]]
    (saved,) = users(session.session_file)
    assert saved["content"] == [text("Both"), image(JPEG, "image/jpeg"), image()]


async def test_the_images_are_copied(
    server: FakeServer, options: dict[str, Any]
) -> None:
    say(server, OPUS)
    mine = [image()]
    async with await create_agent_session(model=OPUS, **options) as session:
        await session.prompt("Look", images=mine)
        mine[0]["data"] = "AAAA"
        mine.clear()
        assert session.session_file
    (saved,) = users(session.session_file)
    assert saved["content"] == [text("Look"), image()]
    assert server.requests[0].raw.decode().count(PNG) == 1


async def test_a_blind_model_gets_the_note_and_a_switch_sends_the_image(
    server: FakeServer, options: dict[str, Any]
) -> None:
    say(server, BLIND)
    say(server, EYES)
    async with await create_agent_session(model=BLIND, **options) as session:
        await session.prompt("Look", images=[image()])
        assert session.session_file
        assert PNG not in server.requests[-1].raw.decode()
        (request,) = asked(server, BLIND)
        assert request["content"] == [text("Look"), text(f"({NOTE}")]
        session.set_model(EYES)
        await session.prompt("And now?")
        assert server.requests[-1].raw.decode().count(PNG) == 1
    assert users(session.session_file)[0]["content"] == [text("Look"), image()]


async def test_an_image_alone_has_no_text_block(
    server: FakeServer, options: dict[str, Any]
) -> None:
    say(server, OPUS)
    async with await create_agent_session(model=OPUS, **options) as session:
        await session.prompt("", images=[image()])
        assert session.session_file
    (request,) = asked(server, OPUS)
    assert request["content"] == [SEEN[OPUS]]
    (saved,) = users(session.session_file)
    assert saved["content"] == [image()]


# 3. A prompt that is queued keeps its images.


@pytest.mark.parametrize("behavior", ["steer", "followUp"])
async def test_a_queued_prompt_keeps_its_images(
    server: FakeServer, options: dict[str, Any], behavior: Literal["steer", "followUp"]
) -> None:
    asking = Asking(server, *anthropic_reply("One"))
    server.reply(*anthropic_reply("Two"))
    async with await create_agent_session(model=OPUS, **options) as session:
        await asking.start(session)
        await session.prompt("Later", images=[image()], streaming_behavior=behavior)
        await asking.finish()
        assert session.session_file
    assert len(server.requests) == 2
    (last,) = asked(server, OPUS, 1)[1:]
    assert last["content"] == [text("Later"), SEEN[OPUS]]
    assert [m["content"] for m in users(session.session_file)] == [
        [text("Go")],
        [text("Later"), image()],
    ]


async def test_an_abort_leaves_a_queued_image_in_the_queue(
    server: FakeServer, options: dict[str, Any]
) -> None:
    asking = Asking(server)
    async with await create_agent_session(model=OPUS, **options) as session:
        await asking.start(session)
        await session.prompt("Later", images=[image()], streaming_behavior="followUp")
        await session.abort()
        await asking.finish()
        # As today, the message that was interrupted is put back first.
        (later, *_) = [
            item for item in session.get_queue()[1] if _typed(item) == "Later"
        ]
        assert later.message["content"] == [text("Later"), image()]
        assert session.clear_queue() == {"steering": [], "followUp": ["Later"]}
        await session.prompt("Again", images=[image()])
        assert session.session_file
    (request,) = asked(server, OPUS, 1)[1:]
    assert request["content"] == [text("Again"), SEEN[OPUS]]


# Counter-cases: checked first, before anything is sent or saved.


@pytest.mark.parametrize(
    "block",
    [
        {"type": "text", "text": "no"},
        "not a block",
        None,
        {"type": "image", "mimeType": "image/png"},
        {"type": "image", "data": "not base64!", "mimeType": "image/png"},
        {"type": "image", "data": "", "mimeType": "image/png"},
        {"type": "image", "data": "AAAA", "mimeType": "text/plain"},
        {"type": "image", "data": 5, "mimeType": "image/png"},
    ],
)
async def test_a_block_that_is_no_image_raises_before_anything(
    server: FakeServer, options: dict[str, Any], block: object
) -> None:
    async with await create_agent_session(model=OPUS, **options) as session:
        with pytest.raises((ValueError, TypeError)) as failed:
            broken: Any = [image(), block]
            await session.prompt("Look", images=broken)
        assert "image 2" in str(failed.value)
        assert "AAAA" not in str(failed.value)
        assert server.requests == []
        assert not file(session).exists()
        assert session.messages == []
        # The session still works.
        say(server, OPUS)
        await session.prompt("Look")
        assert len(server.requests) == 1


async def test_images_with_a_command_raise_and_the_command_does_not_run(
    server: FakeServer, options: dict[str, Any]
) -> None:
    ran: list[str] = []

    def commands(pi: ExtensionAPI) -> None:
        @pi.register_command("note", description="Take a note")
        def _(args: str, ctx: CommandContext) -> None:
            ran.append("note")

    options["extensions"] = [commands]
    async with await create_agent_session(model=OPUS, **options) as session:
        with pytest.raises(ValueError, match="/note"):
            await session.prompt("/note", images=[image()])
        assert ran == []
        assert server.requests == []
        assert not file(session).exists()


async def test_without_images_nothing_changes(
    server: FakeServer, options: dict[str, Any]
) -> None:
    say(server, OPUS)
    async with await create_agent_session(model=OPUS, **options) as session:
        await session.prompt("Look", images=())
        await session.prompt("Again")
        assert session.session_file
    for request in server.requests:
        for message in request.body["messages"]:
            if message["role"] == "user":
                assert all(block["type"] == "text" for block in message["content"])
    assert [m["content"] for m in users(session.session_file)] == [
        [text("Look")],
        [text("Again")],
    ]


# Extensions see them: `input` and `before_agent_start`.


async def test_handlers_see_the_images(
    server: FakeServer, options: dict[str, Any]
) -> None:
    seen: list[dict[str, Any]] = []

    def watching(pi: ExtensionAPI) -> None:
        @pi.on("input")
        def _(event: InputEvent, ctx: ExtensionContext) -> InputDecision:
            seen.append({"input": dict(event)})
            return {"action": "continue"}

        @pi.on("before_agent_start")
        def _(event: Any, ctx: object) -> None:
            seen.append({"before": dict(event)})

    options["extensions"] = [watching]
    say(server, OPUS)
    say(server, OPUS)
    async with await create_agent_session(model=OPUS, **options) as session:
        await session.prompt("Look", images=[image()])
        await session.prompt("Plain")
    inputs = [s["input"] for s in seen if "input" in s]
    assert inputs[0]["images"] == [image()]
    assert "images" not in inputs[1]
    before = [s["before"] for s in seen if "before" in s]
    assert before[0]["images"] == [image()]
    assert "images" not in before[1]


async def test_transform_keeps_the_images_and_handled_sends_nothing(
    server: FakeServer, options: dict[str, Any]
) -> None:
    decisions: list[Literal["continue", "transform", "handled"]] = []

    def rewriting(pi: ExtensionAPI) -> None:
        @pi.on("input")
        def _(event: InputEvent, ctx: ExtensionContext) -> InputDecision:
            action = decisions.pop(0)
            if action == "transform":
                return {"action": "transform", "text": "Changed"}
            return {"action": action}

    options["extensions"] = [rewriting]
    say(server, OPUS)
    say(server, OPUS)
    async with await create_agent_session(model=OPUS, **options) as session:
        decisions[:] = ["transform"]
        await session.prompt("Look", images=[image()])
        decisions[:] = ["handled"]
        await session.prompt("Look again", images=[image()])
        decisions[:] = ["continue"]
        await session.prompt("Last")
        assert session.session_file
    assert len(server.requests) == 2
    (first, *_) = asked(server, OPUS, 0)
    assert first["content"] == [text("Changed"), SEEN[OPUS]]
    assert [m["content"] for m in users(session.session_file)] == [
        [text("Changed"), image()],
        [text("Last")],
    ]


async def test_a_failing_input_handler_is_reported_and_the_message_goes_on(
    server: FakeServer, options: dict[str, Any]
) -> None:
    failures: list[ExtensionError] = []

    def breaking(pi: ExtensionAPI) -> None:
        @pi.on("input")
        def _(event: InputEvent, ctx: ExtensionContext) -> InputDecision:
            raise RuntimeError("broken")

    options["extensions"] = [breaking]
    options["on_extension_error"] = failures.append
    say(server, OPUS)
    async with await create_agent_session(model=OPUS, **options) as session:
        await session.prompt("Look", images=[image()])
        assert session.session_file
    assert len(failures) == 1 and failures[0].event == "input"
    (request,) = asked(server, OPUS)
    assert request["content"] == [text("Look"), SEEN[OPUS]]


async def test_a_message_end_handler_that_removes_the_image(
    server: FakeServer, options: dict[str, Any]
) -> None:
    def removing(pi: ExtensionAPI) -> None:
        @pi.on("message_end")
        def _(event: MessageEnd, ctx: ExtensionContext) -> MessageReplacement | None:
            message = event["message"]
            if message["role"] == "user":
                redacted: TextContent = {"type": "text", "text": "Redacted"}
                return {"message": {**message, "content": [redacted]}}
            return None

    options["extensions"] = [removing]
    say(server, OPUS)
    async with await create_agent_session(model=OPUS, **options) as session:
        await session.prompt("Look", images=[image()])
        assert session.session_file
    (request,) = asked(server, OPUS)
    assert request["content"] == [text("Redacted")]
    assert PNG not in server.requests[0].raw.decode()
    assert PNG not in file(session).read_text(encoding="utf-8")
    (saved,) = users(file(session))
    assert saved["content"] == [text("Redacted")]


# Again, and after a compaction.


async def test_a_retry_sends_the_image_once(
    server: FakeServer, options: dict[str, Any]
) -> None:
    server.reply(status=503)
    say(server, OPUS)
    async with await create_agent_session(model=OPUS, **options) as session:
        await session.prompt("Look", images=[image()])
        assert session.session_file
    assert len(server.requests) == 2
    for request in server.requests:
        assert request.raw.decode().count(PNG) == 1
    assert [m["content"] for m in users(session.session_file)] == [
        [text("Look"), image()]
    ]


async def test_compaction_right_after_an_image_keeps_it_once(
    server: FakeServer, options: dict[str, Any], tmp_path: Path
) -> None:
    """A compaction right after a prompt with an image: the summary is made from the
    texts alone, and the image is kept once, with its question, for the model."""
    filler = "A line of text.\n" * 2_000
    source = write(
        tmp_path / "pi.jsonl",
        user("First"),
        answer(text(filler)),
        user("Second"),
        answer(text(filler)),
        user("Third"),
        answer(text(filler)),
    )
    say(server, OPUS)
    server.reply(*anthropic_reply("Summary"))
    say(server, OPUS)
    options["settings"]["compaction"] = {"keepRecentTokens": 2_000}
    async with await create_agent_session(
        session_file=import_session(source), **options
    ) as session:
        await session.prompt("What number is this?", images=[image()])
        await session.compact()
        assert session.session_file
    # The summary request has the texts and no base64.
    summary = server.requests[1].raw.decode()
    assert "[User]: First" in summary
    assert PNG not in summary
    async with await create_agent_session(
        session_file=session.session_file, **options
    ) as session:
        await session.prompt("After")
    raw = server.requests[-1].raw.decode()
    assert raw.count(PNG) == 1
    # The summary comes first, then the image with its question, word for word.
    users_sent = [
        m for m in server.requests[-1].body["messages"] if m["role"] == "user"
    ]
    assert "compacted" in users_sent[0]["content"][0]["text"]
    assert [text("What number is this?"), SEEN[OPUS]] in [
        m["content"] for m in users_sent
    ]
    assert file(session).read_text(encoding="utf-8").count(PNG) == 1


async def test_overflow_right_after_an_image_keeps_it_once(
    server: FakeServer, options: dict[str, Any], tmp_path: Path
) -> None:
    """A prompt with an image, then one that overflows: after the compaction the image
    is sent again, once, and the summary was made from the texts alone."""
    server.reply(*anthropic_reply("Seen"))
    server.reply(TOO_LONG, status=400)
    server.reply(*anthropic_reply("Summary"))
    server.reply(*anthropic_reply("Summary"))
    server.reply(*anthropic_reply("Again"))
    async with await create_agent_session(
        session_file=history(tmp_path), **options
    ) as session:
        await session.prompt("What number is this?", images=[image()])
        await session.prompt("More")
        assert session.messages[-1].get("stopReason") == "stop"
    # The image, the overflow, two summaries, and the request that is sent again.
    assert [request.raw.decode().count(PNG) for request in server.requests] == [
        1,
        1,
        0,
        0,
        1,
    ]
    sent = [m for m in server.requests[-1].body["messages"] if m["role"] == "user"]
    assert [text("What number is this?"), SEEN[OPUS]] in [m["content"] for m in sent]
    assert file(session).read_text(encoding="utf-8").count(PNG) == 1


# The real `ppi` continues a session with such a message.


async def session_with_an_image(server: FakeServer, options: dict[str, Any]) -> Path:
    say(server, OPUS)
    async with await create_agent_session(model=OPUS, **options) as session:
        await session.prompt("What number is this?", images=[image()])
        assert session.session_file
        return session.session_file


async def test_print_mode_continues_the_session(
    server: FakeServer, options: dict[str, Any]
) -> None:
    path = await session_with_an_image(server, options)
    say(server, OPUS)
    said = run("-p", "--continue", "Go on")
    assert said.returncode == 0, said.stderr
    assert said.stdout == "Seen\n"
    assert PNG not in said.stdout + said.stderr
    (kept, *_) = [
        m for m in server.requests[-1].body["messages"] if m["role"] == "user"
    ]
    assert kept["content"] == [text("What number is this?"), SEEN[OPUS]]
    assert path.read_text(encoding="utf-8").count(PNG) == 1


async def test_trace_page_of_that_session(
    server: FakeServer, options: dict[str, Any]
) -> None:
    put(settings_file(), {"extensions": ["builtin:trace"]})
    say(server, OPUS)
    async with await create_agent_session(model=OPUS, **options) as session:
        await session.prompt("What number is this?", images=[image()])
        assert session.session_file
    listed = run("-p", "/trace")
    assert "[image: image/png]" in listed.stderr
    assert PNG not in listed.stdout + listed.stderr


async def test_terminal_shows_the_image_and_never_its_data(
    server: FakeServer, options: dict[str, Any]
) -> None:
    say(server, OPUS)
    say(server, OPUS)
    async with await create_agent_session(model=OPUS, **options) as session:
        await session.prompt("What number is this?", images=[image()])
        assert session.session_file
    with started(PPI, "-c") as window:
        shown = window.wait("Seen")
        window.send("Go on")
        window.wait_until_idle()
    assert "[image: image/png]" in shown
    assert PNG[:20] not in shown
    (kept, *_) = [
        m for m in server.requests[-1].body["messages"] if m["role"] == "user"
    ]
    assert kept["content"] == [text("What number is this?"), SEEN[OPUS]]
