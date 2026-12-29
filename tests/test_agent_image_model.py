"""`imageModel` in the file of a sub-agent: how it reads images, whatever its parent does.

The issue #80: a sub-agent whose own model reads images, under a parent that reads only
text, with a question and answer from the same reader. `imageModel` in the agent file
means the same as in a preset, for this sub-agent only.
"""

import asyncio
import base64
import json
import re
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, openai_call, openai_reply, openai_tools
from test_builtin import put
from test_cli import run
from test_image_model import JPEG, PICTURE, PNG, URL, sdk_settings
from test_subagent import ON, results

from ppi import ExtensionAPI, create_agent_session

PRESETS = "builtin:presets"
HEAD = "name: look\ndescription: Reads an image.\nmodel: local/eyes\ntools: read"
HEAD_BLIND = HEAD.replace("local/eyes", "local/blind")
HEAD_NO_MODEL = "\n".join(
    line for line in HEAD.split("\n") if not line.startswith("model:")
)
MAIN = "imageModel: main"
LEFT = "\n\n[sub-agent #1, 3 follow-ups left]"

DELEGATE = openai_tools(
    [openai_call("subagent", json.dumps({"agent": "look", "task": "See dot.png"}))]
)
READ = openai_tools([openai_call("read", json.dumps({"path": "dot.png"}))])
LOOK = openai_tools(
    [openai_call("look", json.dumps({"path": "dot.png", "question": "What is it?"}))]
)


def agent(head: str = HEAD, body: str = "Answer from what you see.") -> Path:
    """Write the agent file in the home, as a user would."""
    return put(
        Path.home() / ".ppi" / "agents" / "look.md", f"---\n{head}\n---\n{body}\n"
    )


@pytest.fixture
def picture() -> Path:
    """A PNG and a JPEG in the project."""
    Path("dot.png").write_bytes(base64.b64decode(PNG))
    Path("dot.jpeg").write_bytes(base64.b64decode(JPEG))
    return Path("dot.png")


@pytest.fixture
def on(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Presets with a separate image model, and sub-agents."""
    monkeypatch.setenv("LOCAL_KEY", "local-secret")
    settings = sdk_settings(server)
    settings["extensions"].append(ON)
    put(Path.home() / ".ppi" / "settings.json", settings)
    return settings


def models(server: FakeServer) -> list[str]:
    return [request.body["model"] for request in server.requests]


def declared(server: FakeServer, index: int) -> list[str]:
    return [
        tool["function"]["name"]
        for tool in server.requests[index].body.get("tools", [])
    ]


def messages(server: FakeServer, index: int) -> list[dict[str, Any]]:
    return server.requests[index].body["messages"]


def images_in(sent: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The images that a request holds, as chat completions has them."""
    return [
        block
        for message in sent
        if isinstance(message.get("content"), list)
        for block in message["content"]
        if block.get("type") == "image_url"
    ]


TOLD = (
    "Images go to you, local/eyes: read gives you an image file (PNG, JPEG, GIF, WebP) "
    "as it is, with a line that names the file and its type."
)


def tool_results(sent: list[dict[str, Any]]) -> list[str]:
    return [m["content"] for m in sent if m["role"] == "tool"]


# 1. A parent that reads only text, with a preset whose imageModel is another model.
#    The sub-agent has `imageModel: main` and a model that reads images.


@pytest.mark.parametrize(
    ("preset", "parent"), [("split", "plain"), ("native", "eyes"), (None, "plain")]
)
async def test_the_sub_agent_reads_the_image_itself_and_the_parent_gets_text(
    server: FakeServer,
    on: dict[str, Any],
    picture: Path,
    preset: str | None,
    parent: str,
) -> None:
    agent(f"{HEAD}\n{MAIN}")
    server.reply(*DELEGATE)
    server.reply(*READ)
    server.reply(*openai_reply("A red dot"))
    server.reply(*openai_reply("dot.png shows a red dot"))
    flags = {"preset": preset} if preset else None
    async with await create_agent_session(
        settings=on, extensions=[PRESETS], persist=True, flags=flags
    ) as session:
        await session.prompt("What is in dot.png?")

    # parent, child (read), child (answer), parent (answer)
    assert models(server) == [parent, "eyes", "eyes", parent]
    assert declared(server, 1) == ["read"]
    # The model of the child is told once that read gives it images.
    first = messages(server, 1)
    assert first[1]["content"][0]["text"] == TOLD
    second = messages(server, 2)
    assert images_in(second) == [PICTURE]
    assert tool_results(second) == ["Read image file dot.png [image/png]"]
    # The parent gets only text, from the first request on.
    assert URL not in server.requests[0].raw.decode()
    assert URL not in server.requests[3].raw.decode()
    assert tool_results(messages(server, 3)) == [f"A red dot{LEFT}"]
    # Its own way of reading images is that of its mode, as before.
    assert ("look" in declared(server, 0)) is (preset == "split")
    assert (
        TOLD in server.requests[0].raw.decode()
        if preset == "native"
        else TOLD not in server.requests[0].raw.decode()
    )


# 2. The requests of the parent are byte for byte the same as with the same agent file
#    without `imageModel`, before the sub-agent is used; and its own look works after.


@pytest.mark.parametrize(
    ("preset", "parent"), [("split", "plain"), ("native", "eyes"), (None, "plain")]
)
async def test_the_requests_of_the_parent_are_the_same_as_without_the_key(
    server: FakeServer,
    on: dict[str, Any],
    picture: Path,
    preset: str | None,
    parent: str,
) -> None:
    async def run_with(key: str) -> list[bytes]:
        """The raw requests of the parent with the agent file with this key."""
        agent(f"{HEAD}\n{key}" if key else HEAD)
        server.reply(*openai_reply("Hello"))
        if preset == "split":
            # Its own look, then the answer of the image model and of the parent.
            server.reply(*LOOK)
            server.reply(*openai_reply("It is a red dot."))
            server.reply(*openai_reply("A red dot."))
        flags = {"preset": preset} if preset else None
        begin = len(server.requests)
        async with await create_agent_session(
            settings=on, extensions=[PRESETS], persist=False, flags=flags
        ) as session:
            await session.prompt("What is in dot.png?")
            if preset == "split":
                await session.prompt("Look at it")
        return [request.raw for request in server.requests[begin:]]

    before = await run_with("")
    after = await run_with(MAIN)
    # Byte for byte, but for the IDs of the tool calls, which are made at random.
    ids = rb"call_[0-9a-f]+"
    assert [re.sub(ids, b"call_X", raw) for raw in before] == [
        re.sub(ids, b"call_X", raw) for raw in after
    ]
    # One request of the parent; with `split` its own look, which still works.
    assert len(before) == (4 if preset == "split" else 1)
    assert [r.body["model"] for r in server.requests[len(before) :]] == (
        [parent, parent, "eyes", parent] if preset == "split" else [parent]
    )
    if preset == "split":
        assert tool_results(messages(server, len(before) + 3)) == [
            "[local/eyes]\nIt is a red dot."
        ]


# 4. /preset in the parent while the sub-agent runs changes nothing in it.


async def test_a_preset_in_the_parent_does_not_change_the_sub_agent(
    server: FakeServer, on: dict[str, Any], picture: Path
) -> None:
    agent(f"{HEAD}\n{MAIN}")
    server.reply(*DELEGATE)
    server.reply(*READ)
    server.reply(*openai_reply("A red dot"))
    server.reply(*openai_reply("dot.png shows a red dot"))
    server.reply(*openai_reply("Done"))
    async with await create_agent_session(
        settings=on, extensions=[PRESETS], persist=True, flags={"preset": "split"}
    ) as session:
        await session.prompt("What is in dot.png?")
        assert models(server) == ["plain", "eyes", "eyes", "plain"]
        # The parent switches to a preset with "main", then to one without a mode.
        await session.prompt("/preset native")
        await session.prompt("/preset plain")
        server.reply(*openai_reply("Done"))
        async with await session.create_child_session() as child:
            server.reply(*READ)
            server.reply(*openai_reply("Done"))
            await child.prompt("See")
    # The second child, made without options, follows the parent: no mode now.
    assert models(server)[-2:] == ["plain", "plain"]
    assert URL not in server.requests[-1].raw.decode()


# 3. A separate reader: `imageModel: provider/model` stands behind `look`. The conversation
#    must have `look` itself, as a child session has no tool that its parent lacks.


async def test_a_separate_reader_in_the_file_stands_behind_look(
    server: FakeServer, on: dict[str, Any], picture: Path
) -> None:
    # A second reader, so that the file's choice differs from the preset's.
    on["providers"]["local"]["models"].append(
        {"id": "eyes2", "input": ["text", "image"]}
    )
    put(Path.home() / ".ppi" / "settings.json", on)
    agent(
        "name: look\ndescription: Reads an image.\nmodel: local/blind\n"
        "tools: read, look\nimageModel: local/eyes2"
    )
    server.reply(*DELEGATE)
    server.reply(*LOOK)
    for _ in range(3):
        server.reply(*openai_reply("A red dot"))
    # The parent is in the mode `split`, whose reader is local/eyes: not for this one.
    async with await create_agent_session(
        settings=on, extensions=[PRESETS], persist=True, flags={"preset": "split"}
    ) as session:
        await session.prompt("What is in dot.png?")
        (result,) = results(session)
    assert models(server) == ["plain", "blind", "eyes2", "blind", "plain"]
    assert declared(server, 1) == ["read", "look"]
    assert images_in(messages(server, 2)) == [PICTURE]
    assert messages(server, 2)[-1]["content"][0]["text"] == "What is it?"
    # The child got the answer of its reader, and the parent only the child's answer.
    assert tool_results(messages(server, 3)) == ["[local/eyes2]\nA red dot"]
    assert result == f"A red dot{LEFT}"


# Counter-cases: errors, each names the file and no request goes out.


def stderr_of(server: FakeServer, settings: dict[str, Any], *args: str) -> str:
    put(Path.home() / ".ppi" / "settings.json", settings)
    server.reply(*openai_reply("Hello"))
    result = run("-p", "Hi", *args)
    assert result.returncode == 0, result.stderr
    return result.stderr


@pytest.mark.parametrize(
    ("key", "cause"),
    [
        (
            "imageModel: yes",
            "its imageModel is 'yes'. It is \"main\" or provider/model",
        ),
        (
            "imageModel: local",
            "its imageModel is 'local'. It is \"main\" or provider/model",
        ),
        ("imageModel: /eyes", "its imageModel is '/eyes'. It is \"main\""),
        ("imageModel:", "its imageModel is not a text"),
        ("imageModel: [a]", "its imageModel is not a text"),
        ("imageModel: 5", "its imageModel is not a text"),
        ("imageModel: {a: b}", "its imageModel is not a text"),
        ("imageModel: true", "its imageModel is not a text"),
    ],
)
def test_a_wrong_value_is_an_error_that_names_the_file(
    server: FakeServer, on: dict[str, Any], key: str, cause: str
) -> None:
    agent(f"{HEAD}\n{key}")
    stderr = stderr_of(server, on)
    (line,) = (line for line in stderr.splitlines() if "look.md" in line)
    assert line.startswith("Could not use ") and "look.md: " in line and cause in line


def test_main_with_a_model_that_reads_no_images_names_what_to_add(
    server: FakeServer, on: dict[str, Any]
) -> None:
    agent(f"{HEAD_BLIND}\n{MAIN}")
    stderr = stderr_of(server, on)
    (line,) = (line for line in stderr.splitlines() if "look.md" in line)
    assert "Could not use" in line
    assert (
        'its imageModel is "main", but its model local/blind does not read images'
        in line
    )
    assert (
        'Add "input": ["text", "image"] to its entry in providers.local.models' in line
    )


def test_an_unknown_model_with_image_model_is_an_error_that_names_the_file(
    server: FakeServer, on: dict[str, Any]
) -> None:
    agent(f"{HEAD_BLIND}\n{MAIN}".replace("local/blind", "nowhere/eyes"))
    stderr = stderr_of(server, on)
    (line,) = (line for line in stderr.splitlines() if "look.md" in line)
    assert "Could not use" in line and "its model cannot be used" in line, stderr
    assert "nowhere/eyes" in line


@pytest.mark.parametrize("model", ["local/blind", None])
def test_an_unknown_image_model_is_an_error_that_names_the_file(
    server: FakeServer, on: dict[str, Any], model: str | None
) -> None:
    agent(f"{HEAD_BLIND if model else HEAD_NO_MODEL}\nimageModel: nowhere/eyes")
    stderr = stderr_of(server, on)
    (line,) = (line for line in stderr.splitlines() if "look.md" in line)
    assert "Could not use" in line and "its imageModel cannot be used" in line
    assert "nowhere/eyes" in line


def test_an_agent_with_an_error_is_not_offered(
    server: FakeServer, on: dict[str, Any]
) -> None:
    agent(f"{HEAD}\nimageModel: yes")
    put(Path.home() / ".ppi" / "settings.json", on)
    server.reply(*openai_reply("Hello"))
    result = run("-p", "Hi")
    assert result.returncode == 0, result.stderr
    assert "Could not use" in result.stderr and "look.md" in result.stderr
    (tool,) = (
        t
        for t in server.requests[0].body["tools"]
        if t["function"]["name"] == "subagent"
    )
    # Only `general` is listed: the file with the error is not offered to the model.
    assert "- general:" in tool["function"]["description"]
    assert "look:" not in tool["function"]["description"]


async def test_without_a_model_the_one_of_the_conversation_must_read_images(
    server: FakeServer, on: dict[str, Any], picture: Path
) -> None:
    agent("name: look\ndescription: Reads.\ntools: read\nimageModel: main")
    server.reply(*DELEGATE)
    server.reply(*openai_reply("Done"))
    async with await create_agent_session(
        settings=on, extensions=[PRESETS], model="local/plain"
    ) as session:
        await session.prompt("What is in dot.png?")
        (result,) = results(session)
    assert result.startswith("The sub-agent did not start.")
    assert str(Path.home() / ".ppi" / "agents" / "look.md") in result
    assert (
        'its imageModel is "main", but local/plain, the model of the conversation, does '
        "not read images"
    ) in result
    assert models(server) == ["plain", "plain"]


async def test_a_separate_reader_without_look_in_the_conversation(
    server: FakeServer, on: dict[str, Any], picture: Path
) -> None:
    agent(f"{HEAD}\nimageModel: local/eyes")
    server.reply(*DELEGATE)
    server.reply(*openai_reply("Done"))
    async with await create_agent_session(settings=on, extensions=[PRESETS]) as session:
        await session.prompt("What is in dot.png?")
        (result,) = results(session)
    assert result.startswith("The sub-agent did not start.")
    assert "needs the tool look, which the conversation does not have here" in result
    assert "Turn builtin:presets on" in result
    assert str(Path.home() / ".ppi" / "agents" / "look.md") in result
    assert models(server) == ["plain", "plain"]


async def test_without_presets_on_there_is_no_look_and_an_error(
    server: FakeServer, on: dict[str, Any], picture: Path
) -> None:
    agent(
        "name: look\ndescription: Reads an image.\nmodel: local/blind\n"
        "tools: read, look\nimageModel: local/eyes"
    )
    server.reply(*DELEGATE)
    server.reply(*openai_reply("Done"))
    async with await create_agent_session(settings=on) as session:
        await session.prompt("What is in dot.png?")
        (result,) = results(session)
    assert result.startswith("The sub-agent did not start.")
    assert "needs the tool look, which the conversation does not have here" in result


@pytest.mark.parametrize(
    ("tools", "extensions", "cause"),
    [
        ("read", [ON], "needs builtin:presets, which is not on"),
        ("bash", [ON, PRESETS], "needs the tool read"),
    ],
)
async def test_main_is_an_error_if_nothing_would_give_the_image(
    server: FakeServer,
    on: dict[str, Any],
    tools: str,
    extensions: list[str],
    cause: str,
) -> None:
    agent(f"{HEAD}\n{MAIN}".replace("tools: read", f"tools: {tools}"))
    server.reply(*DELEGATE)
    server.reply(*openai_reply("Done"))
    settings = {**on, "extensions": extensions}
    async with await create_agent_session(settings=settings) as session:
        await session.prompt("What is in dot.png?")
        (result,) = results(session)
    assert "look.md" in result and cause in result
    assert models(server) == ["plain", "plain"]


async def test_a_follow_up_still_has_the_image(
    server: FakeServer, on: dict[str, Any], picture: Path
) -> None:
    agent(f"{HEAD}\n{MAIN}")
    again = {"agent": "look", "task": "Which red?", "follow_up_to": 1}
    server.reply(*DELEGATE)
    server.reply(*READ)
    server.reply(*openai_reply("A red dot"))
    server.reply(*openai_reply("Red"))
    server.reply(*openai_tools([openai_call("subagent", json.dumps(again))]))
    server.reply(*openai_reply("Dark red"))
    server.reply(*openai_reply("Done"))
    async with await create_agent_session(
        settings=on, extensions=[PRESETS], flags={"preset": "split"}
    ) as session:
        await session.prompt("What is in dot.png?")
        await asyncio.to_thread(picture.unlink)
        await session.prompt("/preset native")
        await session.prompt("Ask which red")
    sent = messages(server, 5)
    assert images_in(sent) == [PICTURE]
    assert "A red dot" in json.dumps(sent) and "Which red?" in json.dumps(sent[-1])
    assert URL not in server.requests[6].raw.decode()


def test_a_wrong_file_does_not_take_the_place_of_general(
    server: FakeServer, on: dict[str, Any]
) -> None:
    agent("name: general\ndescription: Mine.\nmodel: local/blind\nimageModel: main")
    server.reply(*openai_reply("Hello"))
    result = run("-p", "Hi")
    assert "does not read images" in result.stderr
    assert "- general: " in server.requests[0].raw.decode()


# 6. A sub-agent that fallback switches to a model without images: text, no error.


async def test_a_fallback_to_a_model_without_images_reads_text(
    server: FakeServer, on: dict[str, Any], picture: Path
) -> None:
    on["extensions"].append("builtin:fallback")
    on |= {"fallbackModels": ["local/eyes", "local/blind"], "retry": {"maxRetries": 0}}
    agent(f"{HEAD}\n{MAIN}")
    server.reply(*DELEGATE)
    server.reply("{}", status=503)
    server.reply(*READ)
    server.reply(*openai_reply("A file"))
    server.reply(*openai_reply("dot.png is a file"))
    async with await create_agent_session(
        settings=on, extensions=[PRESETS], flags={"preset": "split"}
    ) as session:
        await session.prompt("What is in dot.png?")
        await session.wait_for_idle()
        (result,) = results(session)
    assert result == f"A file{LEFT}"
    # parent; child: eyes fails, blind reads, blind answers; parent answers
    assert models(server) == ["plain", "eyes", "blind", "blind", "plain"]
    # Told that read gives images only while the model reads them.
    assert TOLD in server.requests[1].raw.decode()
    for later in server.requests[2:]:
        assert "Images go to you, local/blind" not in later.raw.decode()
    assert URL not in server.requests[3].raw.decode()
    # The model that reads no images gets the file as text.
    assert "IHDR" in server.requests[3].raw.decode()
    assert tool_results(messages(server, 3))[0].startswith("\ufffdPNG")


# 7. An extension that reads pi.child_options in the parent and in a child session.


async def test_an_extension_reads_child_options(
    server: FakeServer, picture: Path
) -> None:
    seen: list[tuple[str, dict[str, Any]]] = []

    def reader(name: str) -> Any:
        def extension(pi: ExtensionAPI) -> None:
            # Already while it loads, as with what is handed on.
            seen.append((name + ":load", pi.child_options))

            @pi.on("session_start")
            def start(event: object, ctx: object) -> None:
                seen.append((name + ":start", pi.child_options))

        return extension

    wanted = {"imageModel": "main", "nested": {"a": [1, 2]}}
    async with await create_agent_session(
        extensions=[reader("one"), "builtin:presets", reader("two")], persist=False
    ) as session:
        assert seen == [
            ("one:load", {}),
            ("two:load", {}),
            ("one:start", {}),
            ("two:start", {}),
        ]
        seen.clear()
        async with await session.create_child_session(options=wanted) as child:
            # Every extension of the child session reads the same, also builtin:presets,
            # and a copy: what one changes is not seen by another.
            assert seen == [
                ("one:load", wanted),
                ("two:load", wanted),
                ("one:start", wanted),
                ("two:start", wanted),
            ]
            seen[0][1]["nested"]["a"].append(3)
            assert seen[1][1] == wanted
            seen.clear()
            await child.reload()
            assert [name for name, _ in seen] == [
                "one:load",
                "two:load",
                "one:start",
                "two:start",
            ]
            assert all(value == wanted for _, value in seen)
            seen.clear()
        # Without `options`, and in the parent, there is an empty mapping.
        async with await session.create_child_session() as child:
            assert seen and all(value == {} for _, value in seen)


@pytest.mark.parametrize("options", [{"a": object()}, {"a": {1, 2}}, ["a"], "a"])
async def test_options_that_do_not_fit_in_json_make_no_child_session(
    options: Any,
) -> None:
    async with await create_agent_session(persist=False) as session:
        with pytest.raises(TypeError, match="options"):
            await session.create_child_session(options=options)
