"""The built-in tools that change files. What they raise is for the model to read."""

import asyncio
import ctypes
import errno
import os
import re
import secrets
import shutil
import stat
import sys
import unicodedata
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from itertools import accumulate, chain, islice, pairwise
from operator import add
from pathlib import Path

from ppi._types import Tool

# One thread makes all changes in the order they were requested, whatever path, link or
# spelling leads to a file.
# shortcut: changes to different files wait for each other too, give each file its own
# queue if a slow disk makes that noticeable.
_QUEUE = ThreadPoolExecutor(1, "ppi-changes")

EDIT: Tool = {
    "name": "edit",
    "description": "Edit a single file using exact text replacement. Every "
    "edits[].oldText must match a unique, non-overlapping region of the original file. "
    "If two changes affect the same block or nearby lines, merge them into one edit "
    "instead of emitting overlapping edits. Do not include large unchanged regions just "
    "to connect distant changes.",
    "parameters": {
        "type": "object",
        "required": ["path", "edits"],
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the file to edit (relative or absolute)",
            },
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["oldText", "newText"],
                    "properties": {
                        "oldText": {
                            "type": "string",
                            "description": "Exact text for one targeted replacement. It "
                            "must be unique in the original file and must not overlap "
                            "with any other edits[].oldText in the same call.",
                        },
                        "newText": {
                            "type": "string",
                            "description": "Replacement text for this targeted edit.",
                        },
                    },
                },
                "description": "One or more targeted replacements. Each edit is matched "
                "against the original file, not incrementally. Do not include "
                "overlapping or nested edits. If two changes touch the same block or "
                "nearby lines, merge them into one edit instead.",
            },
        },
    },
}

WRITE: Tool = {
    "name": "write",
    "description": "Write content to a file. Creates the file if it doesn't exist, "
    "overwrites if it does. Automatically creates parent directories.",
    "parameters": {
        "type": "object",
        "required": ["path", "content"],
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the file to write (relative or absolute)",
            },
            "content": {
                "type": "string",
                "description": "Content to write to the file",
            },
        },
    },
}


# As in pi, except that compatible characters are already gone after normalizing.
_PLAIN = str.maketrans(
    dict.fromkeys("\u2018\u2019\u201a\u201b", "'")
    | dict.fromkeys("\u201c\u201d\u201e\u201f", '"')
    | dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-")
)


async def edit(cwd: str, path: str, edits: list[dict[str, str]]) -> str:
    if not edits:
        raise ValueError("edits must contain at least one replacement.")

    def change() -> str:
        try:
            target, before = _find(cwd, path)
            data = target.read_bytes()
        except OSError as error:
            code = errno.errorcode.get(error.errno or 0, error.strerror)
            raise ValueError(
                f"Could not edit file: {path}. Error code: {code}."
            ) from error
        try:
            content = data.decode()
        except UnicodeDecodeError as error:
            raise ValueError(
                f"{path} is not valid UTF-8, and an edit would damage it: {error}. "
                "Use bash to change it."
            ) from error
        # The model does not see a byte order mark, so it cannot be part of a match.
        text = content.removeprefix("\ufeff")
        mark = content[: len(content) - len(text)]
        _replace(target, before, (mark + apply_edits(text, edits, path)).encode())
        return f"Successfully replaced {len(edits)} block(s) in {path}."

    return await _in_turn(change)


async def write(cwd: str, path: str, content: str) -> str:
    def change() -> str:
        data = content.encode()
        target, before = _find(cwd, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        _replace(target, before, data)
        return f"Successfully wrote to {path}"

    return await _in_turn(change)


def apply_edits(content: str, edits: list[dict[str, str]], path: str) -> str:
    """The content with every edit made, each matched against the original content.

    The rules are pi's. Line endings do not matter for a match, and the content keeps
    its own. If a text is not there exactly, one that differs only in spaces at the end
    of a line, quotes, dashes and other compatible characters matches too, and the lines
    it is on are then normalized. Unlike pi, this also counts matches that overlap, and
    spaces that end the old text only match the end of a line.
    """
    # Every second part is a line ending.
    parts = re.split("(\r\n|\r|\n)", content)
    lines, endings = parts[::2], [*parts[1::2], ""]
    text = "\n".join(lines)
    pairs = [(_unify(edit["oldText"]), _unify(edit["newText"])) for edit in edits]
    single = len(pairs) == 1
    for index, (old, _) in enumerate(pairs):
        if not old:
            name = "oldText" if single else f"edits[{index}].oldText"
            raise ValueError(f"{name} must not be empty in {path}.")

    loose_text = "\n".join(map(_loosen, lines))
    base = text if all(old in text for old, _ in pairs) else loose_text
    matches: list[tuple[int, int, int, str]] = []
    for index, (old, new) in enumerate(pairs):
        exact = _find_all(base, re.escape(old))
        loose_old = _loosen(old)
        end = "" if old.endswith("\n") or old == old.rstrip() else r"(?![^\n])"
        loose = _find_all(loose_text, re.escape(loose_old) + end) if loose_old else []
        count = max(len(exact), len(loose))
        if not count:
            what = "the exact text" if single else f"edits[{index}]"
            raise ValueError(
                f"Could not find {what} in {path}. The {'old text' if single else 'oldText'} "
                "must match exactly including all whitespace and newlines."
            )
        if count > 1:
            what = "the text" if single else f"edits[{index}]"
            raise ValueError(
                f"Found {count} occurrences of {what} in {path}. "
                f"{'The text' if single else 'Each oldText'} must be unique. "
                "Please provide more context to make it unique."
            )
        start, length = (exact[0], len(old)) if exact else (loose[0], len(loose_old))
        matches.append((start, start + length, index, new))
    matches.sort()
    for (_, end_, first, _), (start, _, second, _) in pairwise(matches):
        if end_ > start:
            raise ValueError(
                f"edits[{first}] and edits[{second}] overlap in {path}. Merge them into "
                "one edit or target disjoint regions."
            )

    def position(offset: int) -> tuple[int, int]:
        return base.count("\n", 0, offset), offset - base.rfind("\n", 0, offset) - 1

    if base is loose_text:
        loose_lines = loose_text.split("\n")
        for start, end_, _, _ in matches:
            for line in range(position(start)[0], position(end_ - 1)[0] + 1):
                lines[line] = loose_lines[line]
    kept = "".join(map(add, lines, endings))
    starts = [0, *accumulate(map(len, map(add, lines, endings)))]
    result = ""
    done = 0
    for start, end_, _, new in matches:
        line, column = position(start)
        new = new.replace("\n", _ending(endings, line))
        result = _join(_join(result, kept[done : starts[line] + column]), new)
        line, column = position(end_)
        done = starts[line] + column
    result = _join(result, kept[done:])
    if _unify(result) == text:
        raise ValueError(
            f"No changes made to {path}. The replacement produced identical content."
        )
    return result


def _unify(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _loosen(text: str) -> str:
    lines = unicodedata.normalize("NFKC", text).split("\n")
    return "\n".join(line.rstrip() for line in lines).translate(_PLAIN)


def _find_all(text: str, pattern: str) -> list[int]:
    # A lookahead, so that matches that overlap are found too.
    return [match.start() for match in re.finditer(f"(?={pattern})", text)]


def _ending(endings: list[str], line: int) -> str:
    """The line's own ending, or else a near one. A lone CR counts only without any LF."""
    near = chain(islice(endings, line, None), reversed(endings[:line]))
    return next((e for e in near if "\n" in e), "\r" if "\r" in endings else "\n")


def _join(before: str, after: str) -> str:
    # A CR and an LF that only now meet are two line breaks, not one.
    seam = "\n" if before.endswith("\r") and after.startswith("\n") else ""
    return before + seam + after


async def _in_turn(change: Callable[[], str]) -> str:
    future = _QUEUE.submit(change)
    try:
        return await asyncio.wrap_future(future)
    except asyncio.CancelledError:
        # A change that has begun cannot be stopped. Once the prompt has ended, nothing
        # must change any more.
        if not future.cancel():
            with suppress(Exception):
                await asyncio.wrap_future(future)
        raise


def _find(cwd: str, name: str) -> tuple[Path, os.stat_result | None]:
    """The file behind all links, and what it is now, or None if it does not exist."""
    path = Path(cwd, Path(name).expanduser()).resolve()
    try:
        before = path.stat()
    except FileNotFoundError:
        return path, None
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"{path} is not a regular file. Only those can be changed.")
    # Replacing a file needs no permission for the file itself.
    if not os.access(path, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
    if before.st_nlink > 1:
        raise ValueError(
            f"{path} was not changed: it has {before.st_nlink} hard links, and the "
            "other names would keep the old content. Use bash to change all of them in "
            "place, or first replace this one with a copy of its own."
        )
    return path, before


def _replace(target: Path, before: os.stat_result | None, data: bytes) -> None:
    """Swap in a finished copy, so that a failure leaves the file as it was."""
    copy = target.with_name(f".ppi-{secrets.token_hex(8)}")

    def create(path: str, flags: int) -> int:
        # The content may be private. Only a new file gets the usual permissions.
        return os.open(path, flags, 0o600 if before else 0o666)

    try:
        with open(copy, "xb", opener=create) as stream:
            if before:
                _copy_metadata(target, before, copy)
            stream.write(data)
            stream.flush()
            # Or a power failure could leave the new name with no content.
            os.fsync(stream.fileno())
        copy.replace(target)
    except PermissionError as error:
        raise ValueError(
            f"{target} was not changed: {error.strerror}. A change puts a new file in "
            "place of the old one, so you need write access to its directory, and must "
            "be allowed to give the new file the same owner and group."
        ) from error
    finally:
        copy.unlink(missing_ok=True)


def _copy_metadata(source: Path, before: os.stat_result, copy: Path) -> None:
    os.chown(copy, before.st_uid, before.st_gid)
    if sys.platform == "darwin":
        # shutil leaves out access lists and extended attributes on macOS.
        libc = ctypes.CDLL(None, use_errno=True)
        everything = 7  # COPYFILE_METADATA
        if libc.copyfile(os.fsencode(source), os.fsencode(copy), None, everything):
            raise OSError(ctypes.get_errno(), "Could not copy the permissions")
    else:
        shutil.copystat(source, copy)
    os.utime(copy)
