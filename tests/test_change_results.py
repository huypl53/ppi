"""Each change of a file in one reply gets its result before the next change is made.

So the handlers of `tool_result` see the file as that change left it, which a check
of the file needs. The changes already waited for each other; now they also wait for
the handlers of the result of the one before.
"""

from pathlib import Path

from fake_server import FakeServer, anthropic_reply, anthropic_tools

from ppi import (
    ExtensionAPI,
    ExtensionContext,
    ToolResultEvent,
    ToolResultPatch,
    create_agent_session,
)


async def test_the_next_change_waits_for_the_handlers_of_the_result_before(
    server: FakeServer,
) -> None:
    Path("file.txt").write_text("one\n", encoding="utf-8")  # noqa: ASYNC240
    server.reply(
        *anthropic_tools(
            (
                "edit",
                {"path": "file.txt", "edits": [{"oldText": "one", "newText": "two"}]},
            ),
            (
                "edit",
                {"path": "file.txt", "edits": [{"oldText": "two", "newText": "six"}]},
            ),
        )
    )
    server.reply(*anthropic_reply("Done"))
    seen: list[str] = []

    def extension(pi: ExtensionAPI) -> None:
        @pi.on("tool_result")
        async def look(
            event: ToolResultEvent, _: ExtensionContext
        ) -> ToolResultPatch | None:
            if event["toolName"] == "edit":
                seen.append(Path("file.txt").read_text(encoding="utf-8"))  # noqa: ASYNC240

        return None

    async with await create_agent_session(extensions=[extension]) as session:
        await session.prompt("Go")
    assert seen == ["two\n", "six\n"]
    assert Path("file.txt").read_text(encoding="utf-8") == "six\n"  # noqa: ASYNC240
    assert [
        m["content"][0].get("text")
        for m in session.messages
        if m["role"] == "toolResult"
    ] == ["Successfully replaced 1 block(s) in file.txt."] * 2
