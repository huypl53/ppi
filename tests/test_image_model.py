"""A preset names the model that reads images: a separate one behind `look`, or the main."""

import base64
import json
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, openai_call, openai_reply, openai_tools
from test_builtin import put
from test_cli import PPI, run
from test_sessions import read_all

from ppi import AgentSession, create_agent_session, import_session

PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9"
    "awAAAABJRU5ErkJggg=="
)
JPEG = base64.b64encode(b"\xff\xd8\xff\xe0 another one").decode()
URL = f"data:image/png;base64,{PNG}"
PICTURE = {"type": "image_url", "image_url": {"url": URL}}
"""The image as the chat completions protocol has it."""

ON: dict[str, Any] = {
    "extensions": ["builtin:presets"],
    "defaultProvider": "local",
    "defaultModel": "plain",
    "providers": {
        "local": {
            "baseUrl": "SERVER",
            "apiKey": "$LOCAL_KEY",
            "models": [
                {"id": "eyes", "input": ["text", "image"]},
                {"id": "blind", "input": ["text"]},
            ],
        }
    },
    "presets": {
        "split": {
            "model": "local/plain",
            "thinking": "low",
            "imageModel": "local/eyes",
        },
        "native": {
            "model": "local/eyes",
            "thinking": "high",
            "imageModel": "main",
        },
        "plain": {"model": "local/plain", "thinking": "low"},
    },
}


@pytest.fixture
def settings(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("LOCAL_KEY", "local-secret")
    given = json.loads(json.dumps(ON).replace("SERVER", f"{server.url}/v1"))
    write(given)
    return given


def write(settings: dict[str, Any]) -> None:
    put(Path.home() / ".ppi" / "settings.json", settings)


@pytest.fixture
def picture() -> Path:
    """A PNG and a JPEG in the project."""
    Path("dot.png").write_bytes(base64.b64decode(PNG))
    Path("dot.jpeg").write_bytes(base64.b64decode(JPEG))
    return Path("dot.png")


def sessions() -> list[Path]:
    return sorted(
        (Path.home() / ".ppi" / "sessions").glob("*/*.jsonl"),
        key=lambda path: path.stat().st_mtime,
    )


def newest_session() -> Path:
    files = sessions()
    assert files
    return files[-1]


def last_entries() -> list[dict[str, Any]]:
    return read_all(newest_session())


def last_result(name: str = "look") -> dict[str, Any]:
    """The last result of the tool in the newest session."""
    found = [
        e["message"]
        for e in last_entries()
        if e.get("message", {}).get("role") == "toolResult"
        and e["message"]["toolName"] == name
    ]
    assert found, last_entries()
    return found[-1]


def declared(server: FakeServer, index: int = -1) -> list[str]:
    return [tool["function"]["name"] for tool in server.requests[index].body["tools"]]


def models(server: FakeServer) -> list[str]:
    return [request.body["model"] for request in server.requests]


def look(question: str = "What colour is the dot?", path: str = "dot.png") -> list[Any]:
    """An answer of the main model that calls `look` on a file."""
    return openai_tools(
        [openai_call("look", json.dumps({"path": path, "question": question}))]
    )


def read(path: str = "dot.png") -> list[Any]:
    return openai_tools([openai_call("read", json.dumps({"path": path}))])


def image_request(server: FakeServer, index: int = 1) -> dict[str, Any]:
    """The request to the image model, as chat completions has it."""
    body = server.requests[index].body
    assert body["model"] == "eyes", body
    return body


def asked(body: dict[str, Any]) -> list[Any]:
    return body["messages"][-1]["content"]


def seen_by_main(server: FakeServer, index: int = -1) -> str:
    """What the main model got as the last tool result."""
    last = server.requests[index].body["messages"][-1]
    assert last["role"] == "tool", last
    return last["content"]


# 1. With `split`, a `look` call sends the image and the exact question to the image
#    model. The main model gets only the text answer.


def test_split_sends_the_image_and_the_question_to_the_image_model(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    question = "Which colour is the dot? Answer in one word."
    server.reply(*look(question))
    server.reply(*openai_reply("It is red."))
    server.reply(*openai_reply("The dot is red."))
    result = run("-p", "What is in dot.png?", "--preset", "split")
    assert (result.returncode, result.stdout) == (0, "The dot is red.\n"), result.stderr

    assert models(server) == ["plain", "eyes", "plain"]
    assert "look" in declared(server, 0)
    body = image_request(server, 1)
    assert asked(body) == [{"type": "text", "text": question}, PICTURE]
    assert body.get("tools") in (None, [])

    # The main model gets only the text answer, with the name of the image model.
    assert URL not in server.requests[2].raw.decode()
    assert seen_by_main(server, 2) == "[local/eyes]\nIt is red."

    saved = last_result()
    assert saved["isError"] is False
    assert saved["content"] == [{"type": "text", "text": "[local/eyes]\nIt is red."}]


def test_the_usage_of_the_image_model_counts_in_the_session(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    server.reply(*look())
    server.reply(*openai_reply("Red."))
    server.reply(*openai_reply("The dot is red."))
    assert run("-p", "Go", "--preset", "split").returncode == 0
    usages = [e for e in last_entries() if e["type"] == "usage"]
    assert [(e["kind"], e["model"], e["usage"]["totalTokens"]) for e in usages] == [
        ("look", "eyes", 1200)
    ]
    # Not also in the result, where it would count twice.
    assert "usage" not in last_result()


def test_an_empty_question_is_rejected_before_any_model_call(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    for question in ("", "   ", None):
        server.requests.clear()
        arguments: dict[str, Any] = {"path": "dot.png"}
        if question is not None:
            arguments["question"] = question
        server.reply(*openai_tools([openai_call("look", json.dumps(arguments))]))
        server.reply(*openai_reply("The dot is red."))
        result = run("-p", "Go", "--preset", "split")
        assert result.returncode == 0, result.stderr
        assert models(server) == ["plain", "plain"]
        assert "question" in seen_by_main(server)
        assert last_result()["isError"] is True


def test_a_missing_file_and_one_that_is_no_image_give_an_error(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    Path("notes.txt").write_text("not an image", encoding="utf-8")
    Path("fake.png").write_text("PNG, honest", encoding="utf-8")
    Path("folder").mkdir()
    for name, why in (
        ("nope.png", "nope.png"),
        ("notes.txt", "not an image"),
        ("fake.png", "not an image"),
        ("folder", "not a regular file"),
    ):
        server.requests.clear()
        server.reply(*look("What?", name))
        server.reply(*openai_reply("I could not see it."))
        result = run("-p", "Go", "--preset", "split")
        assert result.returncode == 0, result.stderr
        assert models(server) == ["plain", "plain"]
        assert why in seen_by_main(server)
        assert last_result()["isError"] is True


def test_a_failed_call_to_the_image_model_gives_its_error_with_its_name(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    server.reply(*look())
    server.reply(
        '{"error": {"message": "Rate limit reached", "type": "rate_limit"}}',
        status=429,
        content_type="application/json",
    )
    server.reply(*openai_reply("I could not see it."))
    result = run("-p", "Go", "--preset", "split")
    assert result.returncode == 0, result.stderr
    assert models(server) == ["plain", "eyes", "plain"]
    seen = seen_by_main(server)
    assert "local/eyes" in seen
    assert "429" in seen
    assert last_result()["isError"] is True


def test_a_jpeg_is_told_by_its_content(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    server.reply(*look("What is it?", "dot.jpeg"))
    server.reply(*openai_reply("A dot."))
    server.reply(*openai_reply("A dot."))
    assert run("-p", "Go", "--preset", "split").returncode == 0
    assert asked(image_request(server, 1))[1] == {
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{JPEG}"},
    }


def test_look_takes_png_jpeg_gif_and_webp(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    heads = {
        "a.png": base64.b64decode(PNG),
        "b.jpeg": b"\xff\xd8\xff\xe0xx",
        "c.gif": b"GIF89a\x01\x00\x01\x00",
        "d.webp": b"RIFF\x00\x00\x00\x00WEBPVP8 xx",
        "f.png": b"\xff\xd8\xff\xe0 it is a jpeg",
    }
    for name, data in heads.items():
        Path(name).write_bytes(data)
        server.reply(*look("Q", name))
        server.reply(*openai_reply("Yes."))
        server.reply(*openai_reply("Done."))
        result = run("-p", "Go", "--preset", "split")
        assert result.returncode == 0, result.stderr
    kinds = []
    for name, request in zip(heads, server.requests[1::3], strict=True):
        assert request.body["model"] == "eyes", (name, request.body)
        kinds.append(asked(request.body)[1]["image_url"]["url"].split(";")[0])
    assert kinds == [
        "data:image/png",
        "data:image/jpeg",
        "data:image/gif",
        "data:image/webp",
        "data:image/jpeg",
    ]


def test_a_bmp_is_not_read_as_an_image(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    Path("e.bmp").write_bytes(b"BM\x00\x00\x00\x00 rest")
    server.reply(*look("Q", "e.bmp"))
    server.reply(*openai_reply("Done."))
    result = run("-p", "Go", "--preset", "split")
    assert result.returncode == 0, result.stderr
    assert models(server) == ["plain", "plain"]
    assert "e.bmp is not an image" in seen_by_main(server)
    assert last_result()["isError"] is True


# 2. With `native`, `look` is not among the declared tools, and an image that is read
#    reaches the main model.


def test_native_offers_no_look_and_read_gives_the_image_to_the_main_model(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    server.reply(*read())
    server.reply(*openai_reply("A red dot."))
    result = run("-p", "Go", "--preset", "native")
    assert (result.returncode, result.stdout) == (0, "A red dot.\n"), result.stderr
    tools = declared(server, 0)
    assert "look" not in tools
    assert "read" in tools
    # The model is told once that read gives it images now.
    first = server.requests[0].body["messages"]
    assert first[0]["role"] == "system"
    assert "read gives you an image file" in first[1]["content"][0]["text"]
    assert "local/eyes" in first[1]["content"][0]["text"]
    assert models(server) == ["eyes", "eyes"]
    second = server.requests[1].body["messages"]
    (result_seen,) = [m for m in second if m["role"] == "tool"]
    assert result_seen["content"] == "Read image file dot.png [image/png]"
    attached = second[-1]
    assert attached["role"] == "user"
    assert attached["content"][0] == {
        "type": "text",
        "text": "Attached image(s) from tool result:",
    }
    assert attached["content"][1] == PICTURE
    saved = last_result("read")
    assert saved["isError"] is False
    assert saved["content"] == [
        {"type": "text", "text": "Read image file dot.png [image/png]"},
        {"type": "image", "data": PNG, "mimeType": "image/png"},
    ]


def test_native_read_of_a_text_file_is_as_before(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    Path("notes.txt").write_text("just text\n", encoding="utf-8")
    server.reply(*read("notes.txt"))
    server.reply(*openai_reply("Ok."))
    result = run("-p", "Go", "--preset", "native")
    assert (result.returncode, result.stdout) == (0, "Ok.\n"), result.stderr
    assert seen_by_main(server) == "just text\n"
    assert URL not in server.requests[1].raw.decode()


def test_native_read_of_a_text_file_named_like_an_image_reads_it_as_text(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    """Told by its content and not by its name, as with `look`."""
    Path("fake.png").write_text("PNG, honest\n", encoding="utf-8")
    server.reply(*read("fake.png"))
    server.reply(*openai_reply("Ok."))
    assert run("-p", "Go", "--preset", "native").returncode == 0
    saved = last_result("read")
    assert saved["isError"] is False
    assert saved["content"] == [{"type": "text", "text": "PNG, honest\n"}]


def test_without_image_model_read_stays_as_it_is(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    server.reply(*read())
    server.reply(*openai_reply("A red dot."))
    result = run("-p", "Go", "--preset", "plain")
    assert result.returncode == 0, result.stderr
    assert "look" not in declared(server, 0)
    assert URL not in server.requests[1].raw.decode()
    assert "read gives you an image file" not in server.requests[0].raw.decode()
    assert models(server) == ["plain", "plain"]
    assert last_result("read")["content"][0]["type"] == "text"


# 3. `/preset` switches between the two in one session, and the next request has the
#    right set of tools.


def test_the_command_switches_the_tools_for_the_next_request(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    server.reply(*openai_reply("One"))
    assert run("-p", "Hi").returncode == 0
    path = newest_session()
    assert "look" not in declared(server, 0)

    assert run("-p", "/preset split", "--session", str(path)).returncode == 0
    server.reply(*openai_reply("Two"))
    assert run("-p", "Go", "--session", str(path)).returncode == 0
    assert "look" in declared(server, 1)

    assert run("-p", "/preset native", "--session", str(path)).returncode == 0
    server.reply(*openai_reply("Three"))
    assert run("-p", "Go", "--session", str(path)).returncode == 0
    assert "look" not in declared(server, 2)
    assert server.requests[2].body["model"] == "eyes"

    assert run("-p", "/preset plain", "--session", str(path)).returncode == 0
    server.reply(*openai_reply("Four"))
    assert run("-p", "Go", "--session", str(path)).returncode == 0
    assert "look" not in declared(server, 3)
    assert server.requests[3].body["model"] == "plain"
    assert len(sessions()) == 1
    # The session records each choice, so it is there for an auditor.
    chosen = [
        e["data"]
        for e in last_entries()
        if e["type"] == "custom" and e.get("customType") == "builtin:presets"
    ]
    assert chosen == [{"preset": "split"}, {"preset": "native"}, {"preset": "plain"}]


def test_a_continued_session_has_the_same_tools_again(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    server.reply(*openai_reply("One"))
    assert run("-p", "Hi", "--preset", "split").returncode == 0
    path = newest_session()
    server.reply(*openai_reply("Two"))
    result = run("-p", "Go on", "--session", str(path))
    assert result.returncode == 0, result.stderr
    assert "look" in declared(server, 1)
    # And with native, where the note is not sent a second time.
    assert run("-p", "/preset native", "--session", str(path)).returncode == 0
    server.reply(*openai_reply("Three"))
    assert run("-p", "Go on", "--session", str(path)).returncode == 0
    server.reply(*openai_reply("Four"))
    assert run("-p", "Go on", "--session", str(path)).returncode == 0
    assert "look" not in declared(server, 2)
    assert "look" not in declared(server, 3)
    # The model is told once that read gives it images, also over the resumes.
    assert server.requests[2].raw.decode().count("read gives you an image file") == 1
    assert server.requests[3].raw.decode().count("read gives you an image file") == 1


# 4. `ppi -p --preset split` does the same from the first request.


def test_the_flag_applies_from_the_first_request(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    server.reply(*look())
    server.reply(*openai_reply("Red."))
    server.reply(*openai_reply("The dot is red."))
    result = run("-p", "Go", "--preset", "split")
    assert (result.returncode, result.stdout) == (0, "The dot is red.\n"), result.stderr
    assert "look" in declared(server, 0)


# Counter-cases.


def test_an_unknown_image_model_is_an_error_at_the_start_that_names_the_preset(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    settings["presets"]["split"]["imageModel"] = "nowhere/eyes"
    write(settings)
    for extra in ([], ["--preset", "split"]):
        result = run("-p", "Go", *extra)
        assert (result.returncode, result.stdout) == (1, ""), result.stderr
        assert 'The preset "split" cannot be used' in result.stderr
        assert "nowhere/eyes" in result.stderr
    assert server.requests == []


def test_an_image_model_that_cannot_read_images_names_what_to_add(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    settings["presets"]["split"]["imageModel"] = "local/blind"
    settings["presets"]["main-blind"] = {
        "model": "local/blind",
        "thinking": "low",
        "imageModel": "main",
    }
    write(settings)
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (1, ""), result.stderr
    assert 'The preset "split" cannot be used: its imageModel local/blind' in (
        result.stderr
    )
    assert 'The preset "main-blind" cannot be used: its model local/blind' in (
        result.stderr
    )
    assert '"input": ["text", "image"] to its entry in providers.local.models' in (
        result.stderr
    )
    assert server.requests == []


def test_a_wrong_image_model_key_is_an_error_that_names_the_preset(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    for value in (["local/eyes"], "", 3, True):
        settings["presets"]["split"]["imageModel"] = value
        write(settings)
        result = run("-p", "Go")
        assert (result.returncode, result.stdout) == (1, ""), result.stderr
        assert "presets.split" in result.stderr
        assert "imageModel" in result.stderr
    assert server.requests == []


def test_look_follows_the_tools_option(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    server.reply(*openai_reply("Hello"))
    result = run("-p", "Go", "--preset", "split", "--tools", "read,bash")
    assert (result.returncode, result.stdout) == (0, "Hello\n"), result.stderr
    assert declared(server, 0) == ["read", "bash"]


def test_an_image_that_is_too_large_is_an_error_that_states_the_limit(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    Path("big.png").write_bytes(base64.b64decode(PNG) + b"\x00" * (4 * 1024 * 1024))
    server.reply(*look("What?", "big.png"))
    server.reply(*openai_reply("Red."))
    server.reply(*openai_reply("I could not see it."))
    result = run("-p", "Go", "--preset", "split")
    assert result.returncode == 0, result.stderr
    assert models(server) == ["plain", "plain"]
    seen = seen_by_main(server)
    assert "big.png is 4.0MB, which is too large" in seen
    assert "at most 3.4MB" in seen
    assert last_result()["isError"] is True


def test_a_png_that_is_too_long_is_an_error(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    data = bytearray(base64.b64decode(PNG))
    data[20:24] = (12_000).to_bytes(4)
    Path("page.png").write_bytes(data)
    server.reply(*read("page.png"))
    server.reply(*openai_reply("Too long."))
    result = run("-p", "Go", "--preset", "native")
    assert result.returncode == 0, result.stderr
    assert "page.png is 12,000 pixels long" in seen_by_main(server)
    assert last_result("read")["isError"] is True


async def test_a_reload_keeps_the_preset_chosen_last(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    for chosen, model, has_look in (
        ("native", "eyes", False),
        ("plain", "plain", False),
        ("split", "plain", True),
    ):
        async with await create_agent_session(
            settings=settings,
            extensions=["builtin:presets"],
            flags={"preset": "split"},
        ) as session:
            await session.prompt(f"/preset {chosen}")
            await session.reload()
            server.reply(*openai_reply("Hello"))
            await session.prompt("Go")
            assert models(server)[-1] == model
            assert ("look" in declared(server)) is has_look


async def test_a_flag_that_could_not_be_used_applies_after_the_repair(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    settings["presets"]["split"]["imageModel"] = "local/blind"
    async with await create_agent_session(
        settings=settings,
        extensions=["builtin:presets"],
        flags={"preset": "native"},
    ) as session:
        settings["presets"]["split"]["imageModel"] = "local/eyes"
        await session.reload()
        server.reply(*openai_reply("Hello"))
        await session.prompt("Go")
        assert models(server) == ["eyes"]
        await session.prompt("/preset plain")
        await session.reload()
        assert session.model.id == "plain"


async def test_the_list_shows_the_image_model() -> None:
    from test_extension_ui import User

    ui = User()
    given = json.loads(json.dumps(ON).replace("SERVER", "http://localhost:1/v1"))
    given["presets"]["only"] = {
        "model": "anthropic/claude-opus-5-6",
        "thinking": "low",
        "imageModel": "anthropic/claude-haiku-5-5",
    }
    async with await create_agent_session(
        model="local/plain",
        extensions=["builtin:presets"],
        settings=given,
        ui=ui,
    ) as session:
        await session.prompt("/preset")
    listed = ui.seen[-1][1]
    assert "  split: local/plain, thinking low, images local/eyes" in listed
    assert "  native: local/eyes, thinking high, images main" in listed
    assert "  plain: local/plain, thinking low\n" in listed
    assert "images anthropic/claude-haiku-5-5" in listed


def test_in_the_terminal_the_call_is_shown_without_the_image(
    server: FakeServer, settings: dict, picture: Path, tmp_path: Path
) -> None:
    """What the user sees: the call of `look`, its answer, the list, and the note."""
    import time
    from collections.abc import Callable

    from test_interactive import started

    server.reply(*look("Which colour?"))
    server.reply(*openai_reply("It is red."))
    server.reply(*openai_reply("The dot is red."))
    with started(PPI, "--preset", "split", columns=120) as window:

        def shown(wanted: str | Callable[[str], bool], *, busy: bool = True) -> str:
            def is_there() -> bool:
                text = window.text
                found = wanted(text) if not isinstance(wanted, str) else wanted in text
                return found and (busy or "Ctrl-C to" not in text)

            limit = time.monotonic() + 10
            while not is_there():
                if time.monotonic() > limit or not window._read(
                    max(0.1, limit - time.monotonic())
                ):
                    raise AssertionError(f"{wanted!r} did not appear:\n{window.text}")
            return window.text

        shown(
            lambda text: text.rpartition("\n")[2].startswith("local/plain"), busy=False
        )
        window.send("What is in dot.png?")
        text = shown("The dot is red.", busy=False)
        assert "look" in text
        assert "It is red." in text
        assert PNG[:20] not in text
        window.send("/preset")
        text = shown("images local/eyes", busy=False)
        assert "* split: local/plain, thinking low, images local/eyes" in text
        assert "  native: local/eyes, thinking high, images main" in text
        window.send("/preset native")
        shown("Now using native: local/eyes, thinking high.", busy=False)
        shown("read gives you an image file", busy=False)
        window.send("/quit")
        assert window.leave() == 0
    assert models(server) == ["plain", "eyes", "plain"]
    [path] = (tmp_path / "home").rglob("*.jsonl")
    chosen = [
        e["data"]
        for e in read_all(path)
        if e["type"] == "custom" and e.get("customType") == "builtin:presets"
    ]
    assert chosen == [{"preset": "split"}, {"preset": "native"}]


def test_the_example_of_the_documentation_works(
    server: FakeServer, settings: dict, picture: Path
) -> None:
    """The JSON example of the built-in extensions with `imageModel`, as it is there."""
    from test_guides import examples

    (code,) = [
        code
        for code in examples("docs/reference/built-in-extensions.md", "json")
        if "imageModel" in code
    ]
    given = json.loads(json.dumps(settings))
    given.update(json.loads(code))
    # The example names models of a provider that it leaves to the user, and says
    # nothing of the default model: the presets switch away from it anyway.
    assert '"imageModel": "main"' in code and '"imageModel": "local/eyes"' in code
    write(given)
    server.reply(*look())
    server.reply(*openai_reply("Red."))
    server.reply(*openai_reply("The dot is red."))
    result = run("-p", "Go", "--preset", "split")
    assert (result.returncode, result.stdout) == (0, "The dot is red.\n"), result.stderr
    assert models(server) == ["plain", "eyes", "plain"]
    server.requests.clear()
    server.reply(*read())
    server.reply(*openai_reply("A dot."))
    result = run("-p", "Go", "--preset", "native")
    assert (result.returncode, result.stdout) == (0, "A dot.\n"), result.stderr
    assert "look" not in declared(server, 0)
    assert URL in server.requests[1].raw.decode()


def sdk_settings(server: FakeServer) -> dict[str, Any]:
    given = json.loads(json.dumps(ON).replace("SERVER", f"{server.url}/v1"))
    return given


NOTE = "read gives you an image file"


async def test_after_a_compaction_the_model_is_told_again_that_read_gives_images(
    server: FakeServer, picture: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from test_resume import answer, text, user, write

    monkeypatch.setenv("LOCAL_KEY", "local-secret")
    # A conversation long enough to be compacted.
    long = [user("Start " + "x" * 200_000), answer(text("Ok"))]
    source = write(tmp_path / "pi.jsonl", *long)
    server.reply(*openai_reply("One"))
    server.reply(*openai_reply("Summary"))
    server.reply(*openai_reply("Two"))
    given = {**sdk_settings(server), "compaction": {"keepRecentTokens": 1}}
    async with await create_agent_session(
        model="local/plain",
        settings=given,
        session_file=import_session(source),
        extensions=["builtin:presets"],
    ) as session:
        await session.prompt("/preset native")
        await session.prompt("Go")
        assert server.requests[-1].raw.decode().count(NOTE) == 1
        await session.compact()
        await session.prompt("Go on")
    last = server.requests[-1].raw.decode()
    assert last.count(NOTE) == 1
    # After the summary, which is the first message that the model gets now.
    assert last.index(NOTE) > last.index("Summary")


async def test_a_new_conversation_keeps_the_model_but_no_mode(
    server: FakeServer, picture: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_KEY", "local-secret")
    server.reply(*openai_reply("One"))
    server.reply(*openai_reply("Two"))
    first = await create_agent_session(
        model="local/plain",
        settings=sdk_settings(server),
        extensions=["builtin:presets"],
    )
    await first.prompt("/preset native")
    second = await create_agent_session(
        replaces=first, settings=sdk_settings(server), extensions=["builtin:presets"]
    )
    async with second:
        assert second.model.id == "eyes"
        assert second.thinking_level == "high"
        await second.prompt("Go on")
    assert NOTE not in server.requests[-1].raw.decode()
    assert "look" not in declared(server, -1)


# A child session has the mode of its parent, and its own model and level.

DELEGATE = openai_tools(
    [openai_call("subagent", json.dumps({"agent": "scout", "task": "See"}))]
)


@pytest.mark.parametrize("tools", ["", "tools: read, look", "tools: read"])
def test_a_sub_agent_looks_as_its_parent_does(
    server: FakeServer, settings: dict, picture: Path, tools: str
) -> None:
    settings["extensions"].append("builtin:subagent")
    write(settings)
    head = f"name: scout\ndescription: Finds.\nmodel: local/blind\n{tools}"
    put(Path.home() / ".ppi" / "agents" / "scout.md", f"---\n{head}\n---\n")
    has_look = tools != "tools: read"
    server.reply(*DELEGATE)
    server.reply(*look("What is it?"))
    for _ in range(3):
        server.reply(*openai_reply("A dot"))
    result = run("-p", "Go", "--preset", "split", "--usage")
    assert (result.returncode, result.stdout) == (0, "A dot\n"), result.stderr
    eyes = ["eyes"] if has_look else []
    # `--preset` has not switched the sub-agent to the model of the preset.
    assert models(server) == ["plain", "blind", *eyes, "blind", "plain"]
    assert ("look" in declared(server, 1)) is has_look

    (parent,) = sessions()
    (child,) = parent.parent.glob("*/*.jsonl")
    counted = [
        [(e["kind"], e["usage"]["totalTokens"]) for e in read_all(file) if "kind" in e]
        for file in (parent, child)
    ]
    assert counted == [
        [("subagent", 1200 * (2 + len(eyes)))],
        [("look", 1200) for _ in eyes],
    ]
    requests = len(server.requests)
    assert f"{1000 * requests:,} input" in result.stderr


@pytest.fixture
def ready(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The options of a session that is not saved."""
    monkeypatch.setenv("LOCAL_KEY", "local-secret")
    return {
        "settings": sdk_settings(server),
        "extensions": ["builtin:presets"],
        "persist": False,
    }


async def test_each_child_session_has_the_mode_of_that_moment(
    server: FakeServer, picture: Path, ready: dict[str, Any]
) -> None:
    async def reads(session: AgentSession, model: str | None = None) -> str:
        """What a child session makes of the image, with one request before it."""
        server.requests.clear()
        server.reply(*read())
        server.reply(*openai_reply("Done"))
        async with await session.create_child_session(model=model) as child:
            wanted = model or f"local/{session.model.id}"
            assert f"local/{child.model.id}" == wanted
            await child.prompt("See")
            assert f"local/{child.model.id}" == wanted
        return server.requests[-1].raw.decode()

    # The flag is passed on, and must not switch a child session.
    async with await create_agent_session(
        **ready, flags={"preset": "split"}
    ) as session:
        assert URL not in await reads(session, "local/eyes")
        assert "look" in declared(server)
        await session.prompt("/preset native")
        sent = await reads(session)
        assert URL in sent and sent.count(NOTE) == 1
        assert "look" not in declared(server)
        sent = await reads(session, "local/blind")
        assert URL not in sent and NOTE not in sent and "IHDR" in sent
        assert "omitted" not in sent
        await session.reload()
        assert URL in await reads(session)
        await session.prompt("/preset plain")
        sent = await reads(session, "local/eyes")
        assert URL not in sent and NOTE not in sent
        assert "look" not in declared(server)


async def test_a_child_session_keeps_the_mode_when_it_reloads(
    server: FakeServer, ready: dict[str, Any]
) -> None:
    async with await create_agent_session(**ready) as session:
        await session.prompt("/preset split")
        async with await session.create_child_session(model="local/blind") as child:
            await session.prompt("/preset plain")
            await child.reload()
            server.reply(*openai_reply("Done"))
            await child.prompt("See")
    assert "look" in declared(server)
    assert models(server) == ["blind"]


async def test_a_child_session_is_stopped_by_presets_just_as_its_parent(
    server: FakeServer, ready: dict[str, Any]
) -> None:
    saved: dict[str, Any] = {**ready, "persist": True}
    async with await create_agent_session(
        **saved, flags={"preset": "nosuch"}
    ) as session:
        async with await session.create_child_session() as child:
            await child.prompt("See")
        assert not server.requests
        await session.prompt("Go")
        assert not server.requests
    # Without the flag, the entry that it still waits stops neither.
    server.reply(*openai_reply("Done"))
    async with await create_agent_session(
        **saved, session_file=session.session_file
    ) as session:
        async with await session.create_child_session() as child:
            await child.prompt("See")
    assert models(server) == ["plain"]


@pytest.mark.parametrize(("first", "then"), [("blind", "eyes"), ("eyes", "blind")])
async def test_a_child_session_that_falls_back_reads_as_its_new_model_can(
    server: FakeServer, picture: Path, ready: dict[str, Any], first: str, then: str
) -> None:
    ready["extensions"].append("builtin:fallback")
    ready["settings"] |= {
        "fallbackModels": [f"local/{first}", f"local/{then}"],
        "retry": {"maxRetries": 0},
    }
    async with await create_agent_session(**ready) as session:
        await session.prompt("/preset native")
        server.reply("{}", status=503)
        server.reply(*read())
        server.reply(*openai_reply("Done"))
        async with await session.create_child_session(model=f"local/{first}") as child:
            await child.prompt("See")
            await child.wait_for_idle()
    assert models(server) == [first, then, then]
    assert (URL in server.requests[-1].raw.decode()) is (then == "eyes")
    told = f"Images go to you, local/{then}"
    assert (told in server.requests[1].raw.decode()) is (then == "eyes")
