"""The built-in tools that change files. What they raise is for the model to read."""

import asyncio
import errno
import os
import re
import stat
import unicodedata
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from difflib import SequenceMatcher
from itertools import accumulate, chain, islice, pairwise
from operator import concat
from pathlib import Path
from typing import BinaryIO, Literal

from ppi._nearest import nearest
from ppi._signal import CancelSignal
from ppi._types import Tool, ToolResult


def _start_queue() -> None:
    # One thread makes all changes in the order they were requested, whatever path, link
    # or spelling leads to a file.
    # shortcut: changes to different files wait for each other too, and one that hangs
    # blocks those of every session in this process, and the exit of a program that uses
    # the SDK. Give each file its own queue if a slow disk makes that noticeable.
    global _queue
    _queue = ThreadPoolExecutor(1, "ppi-changes")


_queue: ThreadPoolExecutor
_start_queue()
# A forked process has no threads but its own.
os.register_at_fork(after_in_child=_start_queue)

GIVE_UP = "give up"
"""The message of a cancel that ends the wait for a change that has begun."""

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


type _Place = tuple[int, int]
"""A line and a column."""

type Change = tuple[int, int, int]
"""The first line that an edit touches, the one after the last, and how many it adds."""
type _Tag = Literal["replace", "delete", "insert", "equal"]
type _Code = tuple[_Tag, int, int, int, int]

CONTEXT = 4
"""Unchanged lines that are shown on each side of a change, as in pi."""


async def edit(
    cwd: str, signal: CancelSignal, path: str, edits: list[dict[str, str]]
) -> ToolResult:
    if not edits:
        raise ValueError("edits must contain at least one replacement.")

    def change() -> ToolResult:
        try:
            stream = _open(cwd, path)
        except OSError as error:
            code = errno.errorcode.get(error.errno or 0, error.strerror)
            raise ValueError(
                f"Could not edit file: {path}. Error code: {code}."
            ) from error
        with stream:
            old = stream.read()
            try:
                content = old.decode()
            except UnicodeDecodeError as error:
                raise ValueError(
                    f"{path} is not valid UTF-8, and an edit would damage it: {error}. "
                    "Use bash to change it."
                ) from error
            # The model does not see a byte order mark, so it cannot be part of a match.
            text = content.removeprefix("\ufeff")
            mark = content[: len(content) - len(text)]
            changed, changes = apply_edits(text, edits, path)
            new = (mark + changed).encode()
            done = f"Successfully replaced {len(edits)} block(s) in {path}."
            result: ToolResult = {"content": [{"type": "text", "text": done}]}
            # What only describes the change must not stop it.
            with suppress(Exception):
                result["details"] = _details(
                    path, _unify(text), _unify(changed), changes
                )
            # As in pi, because the description may have taken a while.
            if signal.cancelled:
                raise ValueError("Operation aborted")
            _overwrite(stream, old, new)
        return result

    return await _in_turn(change, signal)


async def write(cwd: str, signal: CancelSignal, path: str, content: str) -> str:
    def change() -> str:
        data = content.encode()
        try:
            stream = _open(cwd, path)
        except FileNotFoundError:
            _create(locate(cwd, path).resolve(), data)
        else:
            with stream:
                _overwrite(stream, stream.read(), data)
        return f"Successfully wrote to {path}"

    return await _in_turn(change, signal)


def apply_edits(
    content: str, edits: list[dict[str, str]], path: str
) -> tuple[str, list[Change]]:
    """The content with every edit made, each matched against the original content.

    The rules are pi's. Line endings do not matter for a match, and the content keeps
    its own. If a text is not there exactly, one that differs only in spaces at the end
    of a line, quotes, dashes and other compatible characters matches too, and the lines
    it is on are then normalized. Unlike pi, each edit is looked up on its own, matches
    that overlap count too, and spaces that end the old text only match loosely at the
    end of a line.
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

    loose_lines = [_loosen(line) for line in lines]
    loose_text = "\n".join(loose_lines)
    normalized: dict[int, str] = {}
    found: list[tuple[bool, _Place, _Place, int, str]] = []
    for index, (old, new) in enumerate(pairs):
        exact = _find(text, old)
        loose_old = _loosen(old)
        others = 0
        if not loose_old:
            loose: list[int] = []
        elif old[-1] != "\n" and old[-1].isspace():
            loose = _find(loose_text + "\n", loose_old + "\n")
            # The exact match is one of these only if nothing follows it on its line.
            if exact and text[exact[0] + len(old) :].partition("\n")[0].strip():
                others = 1
        else:
            loose = _find(loose_text, loose_old)
        count = max(len(exact), len(loose) + others)
        if not count:
            what = "the exact text" if single else f"edits[{index}]"
            raise ValueError(
                f"Could not find {what} in {path}. The {'old text' if single else 'oldText'} "
                "must match exactly including all whitespace and newlines."
                + nearest(lines, loose_lines, loose_old.split("\n"))
            )
        if count > 1:
            what = "the text" if single else f"edits[{index}]"
            raise ValueError(
                f"Found at least 2 occurrences of {what} in {path}. "
                f"{'The text' if single else 'Each oldText'} must be unique. "
                "Please provide more context to make it unique."
            )
        where, start, size = (
            (text, exact[0], len(old))
            if exact
            else (loose_text, loose[0], len(loose_old))
        )
        begin, end = _place(where, start), _place(where, start + size)
        found.append((bool(exact), begin, end, index, new))
        if not exact:
            last = _place(where, start + size - 1)
            for line in range(begin[0], last[0] + 1):
                normalized[line] = loose_lines[line]

    def shift(place: _Place) -> _Place:
        """Where a place in the original text is once its line is normalized."""
        line, column = place
        if line not in normalized:
            return place
        # The mark keeps the spaces before it.
        before = len(_loosen(lines[line][:column] + "|")) - 1
        return line, min(before, len(normalized[line]))

    matches = sorted(
        (shift(begin), shift(end), index, new) if exact else (begin, end, index, new)
        for exact, begin, end, index, new in found
    )
    for (_, end, first, _), (begin, _, second, _) in pairwise(matches):
        if end > begin:
            raise ValueError(
                f"edits[{first}] and edits[{second}] overlap in {path}. Merge them into "
                "one edit or target disjoint regions."
            )

    for line, content_ in normalized.items():
        lines[line] = content_
    ended = list(map(concat, lines, endings))
    kept = "".join(ended)
    starts = [0, *accumulate(map(len, ended))]
    result = ""
    done = 0
    changes: list[Change] = []
    for (line, column), (end_line, end_column), _, new in matches:
        first, added = line, new.count("\n") - (end_line - line)
        if changes and line <= changes[-1][1]:
            # Edits of neighbouring lines are one change.
            first, _, before = changes.pop()
            added += before
        changes.append((first, end_line + 1, added))
        new = new.replace("\n", _ending(endings, line))
        result = _join(_join(result, kept[done : starts[line] + column]), new)
        done = starts[end_line] + end_column
    result = _join(result, kept[done:])
    if _unify(result) == text:
        raise ValueError(
            f"No changes made to {path}. The replacement produced identical content."
        )
    return result, changes


class _Matcher(SequenceMatcher[str]):
    """Searches only in the lines that an edit touches, because the others are equal.

    In a whole file, difflib would pair up nothing where many lines are the same.
    """

    def __init__(
        self, before: list[str], after: list[str], changes: list[Change]
    ) -> None:
        super().__init__()
        self._codes: list[_Code] = []
        at = new_at = 0
        for first, last, added in changes:
            new_first = new_at + first - at
            end = min(last, len(before))
            new_end = min(new_first + last - first + added, len(after))
            self._add("equal", at, first, new_at, new_first)
            touched = SequenceMatcher(a=before[first:end], b=after[new_first:new_end])
            for tag, i, i_end, j, j_end in touched.get_opcodes():
                self._add(
                    tag, first + i, first + i_end, new_first + j, new_first + j_end
                )
            at, new_at = end, new_end
        self._add("equal", at, len(before), new_at, len(after))

    def _add(self, tag: _Tag, i: int, i_end: int, j: int, j_end: int) -> None:
        # Equal lines have to be in one piece to be counted as context.
        if tag == "equal" and self._codes and self._codes[-1][0] == tag:
            _, i, _, j, _ = self._codes.pop()
        self._codes.append((tag, i, i_end, j, j_end))

    def get_opcodes(self) -> list[_Code]:
        return [*self._codes]


def _details(path: str, old: str, new: str, changes: list[Change]) -> dict[str, object]:
    """What an edit changed, in the format that pi stores and shows.

    The texts have plain line feeds. Difflib can pair up other lines than pi does.
    """
    before, after = _lines(old), _lines(new)
    matcher = _Matcher(before, after, changes)
    width = len(str(max(old.count("\n"), new.count("\n")) + 1))
    gap = f" {'':{width}} ..."
    diff: list[str] = []
    patch = [f"--- {path}", f"+++ {path}"]
    first_changed: int | None = None
    end = 0

    def add(sign: str, lines: list[str], first: int, last: int) -> None:
        for number, line in enumerate(lines[first:last], first + 1):
            text = line.removesuffix("\n")
            diff.append(f"{sign}{number:{width}} {text}")
            patch.append(sign + text)
            if text == line:
                patch.append("\\ No newline at end of file")

    for group in matcher.get_grouped_opcodes(CONTEXT):
        start, new_start = group[0][1], group[0][3]
        end, new_end = group[-1][2], group[-1][4]
        size, new_size = end - start, new_end - new_start
        if start:
            diff.append(gap)
        # An empty range is named by the line before it.
        patch.append(
            f"@@ -{start + 1},{size} +{new_start + bool(new_size)},{new_size} @@"
        )
        for tag, i, i_end, j, j_end in group:
            if tag == "equal":
                add(" ", before, i, i_end)
                continue
            if first_changed is None:
                first_changed = j + 1
            add("-", before, i, i_end)
            add("+", after, j, j_end)
    if end < len(before):
        diff.append(gap)
    return {
        "diff": "\n".join(diff),
        "patch": "\n".join(patch) + "\n",
        "firstChangedLine": first_changed,
    }


def _lines(text: str) -> list[str]:
    """The lines with their line feeds, which the last one may lack."""
    *lines, last = text.split("\n")
    return [*(line + "\n" for line in lines), *([last] if last else [])]


def _unify(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _loosen(text: str) -> str:
    lines = unicodedata.normalize("NFKC", text).split("\n")
    return "\n".join(line.rstrip() for line in lines).translate(_PLAIN)


def _find(text: str, part: str) -> list[int]:
    """The first two places of the part, which may overlap."""
    first = text.find(part)
    second = text.find(part, first + 1) if first >= 0 else -1
    return [place for place in (first, second) if place >= 0]


def _place(text: str, offset: int) -> _Place:
    return text.count("\n", 0, offset), offset - text.rfind("\n", 0, offset) - 1


def _ending(endings: list[str], line: int) -> str:
    """The line's own ending, or else a near one. A lone CR counts only without any LF."""
    near = chain(islice(endings, line, None), reversed(endings[:line]))
    return next((e for e in near if "\n" in e), "\r" if "\r" in endings else "\n")


def _join(before: str, after: str) -> str:
    # A CR and an LF that only now meet are two line breaks, not one.
    seam = "\n" if before.endswith("\r") and after.startswith("\n") else ""
    return before + seam + after


async def _in_turn[T](change: Callable[[], T], signal: CancelSignal) -> T:
    def begin() -> T:
        if signal.cancelled:
            raise ValueError("Operation aborted")
        return change()

    future = _queue.submit(begin)
    while True:
        try:
            return await asyncio.wrap_future(future)
        except asyncio.CancelledError as error:
            # A change that has begun cannot be stopped, so its result still counts, until
            # the session gives it up.
            if future.cancel() or error.args == (GIVE_UP,):
                raise


def locate(cwd: str, name: str) -> Path:
    # As in pi. Other names that start with a tilde are ordinary files.
    if name == "~" or name.startswith("~/"):
        return Path(name).expanduser()
    return Path(cwd, name)


def _open(cwd: str, name: str) -> BinaryIO:
    path = locate(cwd, name).resolve()
    # Anything else, such as a pipe or a terminal, could keep us waiting forever.
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError(f"{path} is not a regular file. Only those can be changed.")
    # Without a buffer, whose content would be written again when the file is closed.
    return path.open("r+b", buffering=0)


def _create(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("xb", buffering=0)
    try:
        with stream:
            _fill(stream, data)
    except OSError as error:
        failure = f"Could not write {path}: {error.strerror}."
        try:
            path.unlink()
        except OSError as second:
            raise ValueError(
                f"{failure} An incomplete file stays behind, because deleting it failed "
                f"too: {second.strerror}."
            ) from error
        raise ValueError(f"{failure} The file was not created.") from error


def _overwrite(stream: BinaryIO, old: bytes, new: bytes) -> None:
    # shortcut: a kill or a power failure in the middle leaves the file damaged, as in
    # pi. Swap in a finished copy if that matters more than the file's links, owner,
    # access list and mount, which a copy can lose.
    try:
        _fill(stream, new)
    except OSError as error:
        failure = f"Could not write {stream.name}: {error.strerror}."
        try:
            _fill(stream, old)
        except OSError as second:
            raise ValueError(
                f"{failure} Putting the old content back failed too: {second.strerror}. "
                "The file may be damaged: read it before you go on."
            ) from error
        raise ValueError(f"{failure} The file is unchanged.") from error


def _fill(stream: BinaryIO, data: bytes) -> None:
    stream.seek(0)
    rest = memoryview(data)
    while rest:
        rest = rest[stream.write(rest) :]
    # Only now, so that the old content keeps its space on the disk until then.
    stream.truncate()
    # Some disks report only now that they are full.
    os.fsync(stream.fileno())
