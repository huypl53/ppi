"""How much of the context an image takes, before the provider has counted it."""

import base64
import math
from typing import Literal

from ppi._types import ImageContent

MAX_TOKENS = 1200
"""What pi counts for each image."""
PATCH = 28
"""Claude counts one token for each square of so many pixels. OpenAI counts a little less."""
HEAD = 1 << 18
"""How many characters to look at. A JPEG can have a preview and a color profile first."""


def image_tokens(image: ImageContent) -> int:
    """An estimate from the size in pixels. Unlike in pi, a small image counts less."""
    try:
        width, height = _size(base64.b64decode(image["data"][:HEAD]))
    except (ValueError, IndexError):
        return MAX_TOKENS
    tokens = math.ceil(width / PATCH) * math.ceil(height / PATCH)
    return min(tokens, MAX_TOKENS) or MAX_TOKENS


def _size(data: bytes) -> tuple[int, int]:
    """The width and height. Raises a ValueError or IndexError if they are not there."""
    if data.startswith(b"\x89PNG\r\n\x1a\n") and data[12:16] == b"IHDR":
        return _number(data, 16, 4, "big"), _number(data, 20, 4, "big")
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return _number(data, 6, 2), _number(data, 8, 2)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return _webp_size(data)
    if data[:2] == b"\xff\xd8":
        return _jpeg_size(data)
    raise ValueError("not an image that is known")


def _number(
    data: bytes, start: int, length: int, order: Literal["big", "little"] = "little"
) -> int:
    part = data[start : start + length]
    if len(part) < length:
        raise ValueError("cut off")
    return int.from_bytes(part, order)


def _webp_size(data: bytes) -> tuple[int, int]:
    match data[12:16]:
        case b"VP8X":
            return _number(data, 24, 3) + 1, _number(data, 27, 3) + 1
        case b"VP8L":
            bits = _number(data, 21, 4)
            return (bits & 0x3FFF) + 1, (bits >> 14 & 0x3FFF) + 1
        case b"VP8 ":
            return _number(data, 26, 2) & 0x3FFF, _number(data, 28, 2) & 0x3FFF
    raise ValueError("an unknown kind of WebP")


def _jpeg_size(data: bytes) -> tuple[int, int]:
    place = 2
    while data[place] == 0xFF:
        kind = data[place + 1]
        if kind == 0xFF:  # A byte that only fills.
            place += 1
        elif 0xC0 <= kind <= 0xCF and kind not in (0xC4, 0xC8, 0xCC):
            height = _number(data, place + 5, 2, "big")
            return _number(data, place + 7, 2, "big"), height
        else:
            place += 2 + _number(data, place + 2, 2, "big")
    raise ValueError("no size")
