"""What an edit changed, in the text that pi 1.11.0 stores for the same edit.

Difflib pairs up other lines than pi's library does, so this follows that library,
jsdiff 8.0.4, and pi's `generateEditDiff`.
"""

CONTEXT = 4
MARGIN = 32
"""Unchanged lines that are compared on each side of a change."""

MAX_STEPS = 3_000_000
"""About a second, and enough for a thousand changes or 1,700 new lines for as many."""

type Change = tuple[int, int, int]
"""The first and last old line that an edit touches, and how many lines it adds."""
type _Part = tuple[str, list[str]]
"""Lines that go together, and the sign that a patch has before them."""


def edit_details(
    path: str, old: str, new: str, changes: list[Change]
) -> dict[str, object]:
    """The `diff`, `patch` and `firstChangedLine` of two texts with plain line feeds.

    The changes are sorted, and no two of them overlap. Unlike pi, whose time grows with
    the square of the changed lines, this looks for the shortest difference only up to
    MAX_STEPS. After that, all lines that an edit touches count as changed.
    """
    old_lines, new_lines = _lines(old), _lines(new)
    width = len(str(max(old.count("\n"), new.count("\n")) + 1))
    gap = f" {'':{width}} ..."
    diff: list[str] = []
    patch = [f"--- {path}", f"+++ {path}"]
    first_changed: int | None = None
    windows = _windows(changes, MARGIN, len(old_lines), len(new_lines))
    blocks = _windows(changes, 1, len(old_lines), len(new_lines))
    left = MAX_STEPS
    for start, end, new_start, new_end in windows:
        parts, left = _compare(old_lines[start:end], new_lines[new_start:new_end], left)
        if parts is None:
            parts = []
            at = start
            for block in blocks:
                if start <= block[0] < end:
                    parts.append((" ", old_lines[at : block[0]]))
                    parts += _replaced(
                        old_lines[block[0] : block[1]], new_lines[block[2] : block[3]]
                    )
                    at = block[1]
            parts = _joined([*parts, (" ", old_lines[at:end])])
        shown, first = _show(parts, start + 1, new_start + 1, width, gap)
        if first_changed is None:
            first_changed = first
        if diff and shown and diff[-1] == shown[0] == gap:
            del shown[0]
        diff += shown
        patch += _hunks(parts, start + 1, new_start + 1)
    return {
        "diff": "\n".join(diff),
        "patch": "\n".join(patch) + "\n",
        "firstChangedLine": first_changed,
    }


def _lines(text: str) -> list[str]:
    lines = [line + "\n" for line in text.split("\n")]
    last = lines.pop()[:-1]
    return [*lines, last] if last else lines


def _windows(
    changes: list[Change], margin: int, total: int, new_total: int
) -> list[tuple[int, int, int, int]]:
    """The old and the new lines to compare. Changes that are close share a window."""
    windows: list[tuple[int, int, int, int]] = []
    before = 0
    for first, last, added in changes:
        start, end = max(first - margin, 0), min(last + 1 + margin, total)
        after = before + added
        if windows and start <= windows[-1][1]:
            start, previous, new_start, _ = windows.pop()
            end = max(previous, end)
        else:
            new_start = start + before
        # The last line may have gained or lost its line feed.
        new_end = end + after if end < total else new_total
        windows.append((start, end, new_start, new_end))
        before = after
    return windows


type _Steps = tuple[str, int, _Steps | None]
"""A sign, how many lines have it, and the steps before."""


def _compare(
    old: list[str], new: list[str], steps_left: int
) -> tuple[list[_Part] | None, int]:
    """The shortest way from old to new. Of several, it is the one that jsdiff finds.

    None if it takes too many steps. Also returns how many are left.
    """
    total_old, total_new = len(old), len(new)
    # How far into the old lines a path leads that has so many more old than new lines.
    paths: dict[int, tuple[int, _Steps | None]] = {}
    low, high = -total_old - total_new, total_old + total_new
    size = 0
    while steps_left > 0:
        diagonals = range(max(low, -size), min(high, size) + 1, 2)
        steps_left -= len(diagonals)
        for diagonal in diagonals:
            removing = paths.pop(diagonal - 1, None)
            adding = paths.get(diagonal + 1)
            if size == 0:
                at, steps = 0, None
            else:
                can_add = adding and 0 <= adding[0] - diagonal - 1 < total_new
                can_remove = removing and removing[0] < total_old
                if (
                    adding
                    and can_add
                    and not (removing and can_remove and removing[0] >= adding[0])
                ):
                    (at, steps), sign = adding, "+"
                elif removing and can_remove:
                    (at, steps), sign = removing, "-"
                    at += 1
                else:
                    paths.pop(diagonal, None)
                    continue
                if steps and steps[0] == sign:
                    steps = sign, steps[1] + 1, steps[2]
                else:
                    steps = sign, 1, steps
            begin, new_at = at, at - diagonal
            while at < total_old and new_at < total_new and old[at] == new[new_at]:
                at += 1
                new_at += 1
            if at > begin:
                steps = " ", at - begin, steps
            if at >= total_old and new_at >= total_new:
                return _parts(steps, old, new), steps_left
            paths[diagonal] = at, steps
            if at >= total_old:
                high = min(high, diagonal - 1)
            if new_at >= total_new:
                low = max(low, diagonal + 1)
        size += 1
    return None, 0


def _replaced(old: list[str], new: list[str]) -> list[_Part]:
    start, end = 0, min(len(old), len(new))
    while start < end and old[start] == new[start]:
        start += 1
    kept = 0
    while kept < end - start and old[-1 - kept] == new[-1 - kept]:
        kept += 1
    return [
        (" ", old[:start]),
        ("-", old[start : len(old) - kept]),
        ("+", new[start : len(new) - kept]),
        (" ", old[len(old) - kept :]),
    ]


def _joined(parts: list[_Part]) -> list[_Part]:
    joined: list[_Part] = []
    for sign, lines in parts:
        if lines and joined and joined[-1][0] == sign:
            lines = joined.pop()[1] + lines
        if lines:
            joined.append((sign, lines))
    return joined


def _parts(steps: _Steps | None, old: list[str], new: list[str]) -> list[_Part]:
    ordered: list[tuple[str, int]] = []
    while steps:
        sign, count, steps = steps
        ordered.append((sign, count))
    parts: list[_Part] = []
    at = new_at = 0
    for sign, count in reversed(ordered):
        if sign == "+":
            parts.append((sign, new[new_at : new_at + count]))
        else:
            parts.append((sign, old[at : at + count]))
            at += count
        if sign != "-":
            new_at += count
    return parts


def _show(
    parts: list[_Part], line: int, new_line: int, width: int, gap: str
) -> tuple[list[str], int | None]:
    """The lines with their numbers, and the first changed line of the new text."""
    shown: list[str] = []
    first: int | None = None
    for index, (sign, lines) in enumerate(parts):
        count = len(lines)
        if sign == " ":
            # The lines after the last change, and those before the next one.
            head = CONTEXT if index else 0
            tail = CONTEXT if index < len(parts) - 1 else 0
            skipped = range(head, max(count - tail, head))
            for offset, text in enumerate(lines):
                if offset not in skipped:
                    shown.append(f" {line + offset:{width}} {text.removesuffix('\n')}")
                elif offset == head:
                    shown.append(gap)
        else:
            if first is None:
                first = new_line
            number = new_line if sign == "+" else line
            shown += [
                f"{sign}{number + offset:{width}} {text.removesuffix('\n')}"
                for offset, text in enumerate(lines)
            ]
        if sign != "+":
            line += count
        if sign != "-":
            new_line += count
    return shown, first


def _hunks(parts: list[_Part], line: int, new_line: int) -> list[str]:
    output: list[str] = []
    hunk: list[str] = []
    counts = {" ": 0, "-": 0, "+": 0}

    def add(sign: str, lines: list[str]) -> None:
        counts[sign] += len(lines)
        for text in lines:
            hunk.append(sign + text.removesuffix("\n"))
            if not text.endswith("\n"):
                hunk.append("\\ No newline at end of file")

    def close() -> None:
        old, new = counts[" "] + counts["-"], counts[" "] + counts["+"]
        # An empty range is named by the line before it.
        start, new_start = line - old - (not old), new_line - new - (not new)
        output.append(f"@@ -{start},{old} +{new_start},{new} @@")
        output.extend(hunk)
        hunk.clear()
        counts.update({" ": 0, "-": 0, "+": 0})

    for index, (sign, lines) in enumerate(parts):
        last = index == len(parts) - 1
        if sign != " ":
            add(sign, lines)
        elif index and not last and len(lines) <= 2 * CONTEXT:
            add(sign, lines)
        else:
            if index:
                add(sign, lines[:CONTEXT])
                line += min(len(lines), CONTEXT)
                new_line += min(len(lines), CONTEXT)
                close()
                line -= min(len(lines), CONTEXT)
                new_line -= min(len(lines), CONTEXT)
            if not last:
                add(sign, lines[-CONTEXT:])
        if sign != "+":
            line += len(lines)
        if sign != "-":
            new_line += len(lines)
    if hunk:
        close()
    return output
