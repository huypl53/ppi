"""An image counts by its size in the context, until the provider has counted it (#90)."""

import base64
from pathlib import Path
from typing import Any

import pytest
from fake_server import FakeServer, anthropic_reply, anthropic_tools
from test_compaction import compactions, history, opened
from test_resume import text

from ppi import ExtensionAPI
from ppi._models import estimated_tokens

PNG = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"


def png(width: int, height: int) -> bytes:
    return PNG + width.to_bytes(4, "big") + height.to_bytes(4, "big")


def little(*sides: int, length: int = 2) -> bytes:
    return b"".join(side.to_bytes(length, "little") for side in sides)


JPEG_SIZE = b"\0\x11\x08" + (550).to_bytes(2, "big") + (800).to_bytes(2, "big")
PAGES = {
    "png": png(800, 550),
    "gif": b"GIF89a" + little(800, 550),
    "jpeg": b"\xff\xd8\xff\xe0\0\x04ab\xff\xc4\0\x03a\xff\xc0" + JPEG_SIZE,
    "progressive jpeg": b"\xff\xd8\xff\xe1\0\x04ab\xff\xff\xc2" + JPEG_SIZE,
    "webp": b"RIFF\0\0\0\0WEBPVP8 " + bytes(10) + little(800, 550),
    "lossless webp": b"RIFF\0\0\0\0WEBPVP8L"
    + bytes(5)
    + little(799 | 549 << 14, length=4),
    "extended webp": b"RIFF\0\0\0\0WEBPVP8X" + bytes(8) + little(799, 549, length=3),
}


def block(data: bytes) -> dict[str, Any]:
    encoded = base64.b64encode(data).decode()
    return {"type": "image", "data": encoded, "mimeType": "image/png"}


def tokens(*data: bytes) -> int:
    message: Any = {
        "role": "toolResult",
        "toolCallId": "a",
        "toolName": "look",
        "content": [block(one) for one in data],
        "isError": False,
        "timestamp": 0,
    }
    return estimated_tokens(message)


@pytest.mark.parametrize("kind", PAGES)
def test_a_page_counts_by_its_size(kind: str) -> None:
    assert tokens(*[PAGES[kind]] * 20) == 20 * 29 * 20
    for length in range(len(PAGES[kind])):
        assert tokens(PAGES[kind][:length]) == 1200, length


def test_the_most_is_as_before() -> None:
    assert tokens(png(1, 1)) == 1
    for data in (png(4000, 3000), png(0, 550), b"no image"):
        assert tokens(data) == 1200


@pytest.mark.parametrize(("side", "compacts"), [((800, 550), 0), ((1600, 1100), 1)])
async def test_small_images_do_not_compact_too_early(
    server: FakeServer, tmp_path: Path, side: tuple[int, int], compacts: int
) -> None:
    async def look() -> Any:
        """Look."""
        return {"content": [text("The pages"), *[block(png(*side))] * 8]}

    def extension(pi: ExtensionAPI) -> None:
        pi.register_tool(look)

    # Compacted above 47,616. The provider counted 38,000 before the images.
    window = {"id": "claude-opus-5-6", "contextWindow": 64_000, "maxTokens": 32_000}
    settings: Any = {"providers": {"anthropic": {"models": [window]}}}
    first, *rest = anthropic_tools(("look", {}))
    count = '"input_tokens": 25'
    assert isinstance(first, str) and count in first
    server.reply(first.replace(count, '"input_tokens": 38000'), *rest)
    if compacts:
        server.reply(*anthropic_reply("Summary"))
    server.reply(*anthropic_reply("Seen"))
    async with await opened(
        history(tmp_path),
        model="anthropic/claude-opus-5-6",
        extensions=[extension],
        settings=settings,
    ) as session:
        await session.prompt("Look")
        assert session.last_assistant_text == "Seen"
        assert len(compactions(session)) == compacts
    if not compacts:
        # What the answer may have: the window without 38,000, 8 images and 15%.
        assert 14_500 < server.requests[1].body["max_tokens"] < 17_400
