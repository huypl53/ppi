"""What differs between two JSON values, for the `change` of an audit entry."""

import base64
import hashlib
import json
import re
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterator
from itertools import pairwise, zip_longest
from typing import cast

type Part = dict[str, object]
"""One place that differs: its `path`, and what was there `before` and `after`."""

_NONE = -1
"""The number of an item that the other list does not have."""

_CELLS = 40_000
"""How many pairs of items are compared to find those that belong together."""

_DATA_URL = re.compile(
    r"data:(image/[\w.+-]{1,99})(?:;[\w.+=-]{1,99}){0,9};base64,([\w+/=-]+)"
)


def difference(
    before: object, after: object, path: tuple[str | int, ...] = ()
) -> list[Part]:
    """The parts that lead from one value to the other. Empty if they are the same JSON.

    They are copies. The numbers in a path are those after the change, and only the last
    one of something that was removed is that before it.
    """
    here = [*path]
    if isinstance(before, dict) and isinstance(after, dict):
        if before.get("data") != after.get("data"):
            before, after = _light(before), _light(after)
        found: list[Part] = []
        for key in before | after:
            if key not in after:
                found.append({"path": [*here, key], "before": _light(before[key])})
            elif key not in before:
                found.append({"path": [*here, key], "after": _light(after[key])})
            else:
                found += difference(before[key], after[key], (*path, key))
        return found
    if isinstance(before, list) and isinstance(after, list):
        found = []
        for i, j in _pairs(before, after):
            if j == _NONE:
                found.append({"path": [*here, i], "before": _light(before[i])})
            elif i == _NONE:
                found.append({"path": [*here, j], "after": _light(after[j])})
            elif _type(before[i]) == _type(after[j]):
                found += difference(before[i], after[j], (*path, j))
            else:
                both = {"before": _light(before[i]), "after": _light(after[j])}
                found.append({"path": [*here, j], **both})
        return found
    if _text(before) == _text(after):
        return []
    if isinstance(before, str) and isinstance(after, str):
        if "\n" in before or "\n" in after:
            return [{"path": here, **_lines(before.split("\n"), after.split("\n"))}]
    return [{"path": here, "before": _light(before), "after": _light(after)}]


def _lines(before: list[str], after: list[str]) -> Part:
    """From the first line that differs to the last one."""
    start, end = _equal_ends(before, after)
    sides = {
        name: _light("\n".join(lines[start : len(lines) - end]))
        for name, lines in (("before", before), ("after", after))
        if len(lines) > start + end
    }
    return {"line": start + 1, **sides}


def _equal_ends(before: list[str], after: list[str]) -> tuple[int, int]:
    """How many are the same at the start, and how many of the others at the end."""
    most = min(len(before), len(after))
    start = next((i for i in range(most) if before[i] != after[i]), most)
    rest = range(1, most - start + 1)
    end = next((i - 1 for i in rest if before[-i] != after[-i]), most - start)
    return start, end


def _pairs(before: list[object], after: list[object]) -> Iterator[tuple[int, int]]:
    """The items that belong together, in order, without most of those that are the same.

    Items that both lists have once divide them, so that long lists stay fast.
    """
    old, new = [_text(item) for item in before], [_text(item) for item in after]
    counts, places = Counter(old), {text: j for j, text in enumerate(new)}
    once = {text for text, count in Counter(new).items() if count == counts[text] == 1}
    same = [(i, places[text]) for i, text in enumerate(old) if text in once]
    edges = [(-1, -1), *_in_order(same), (len(old), len(new))]
    for (i, j), (next_i, next_j) in pairwise(edges):
        i, j = i + 1, j + 1
        start, end = _equal_ends(old[i:next_i], new[j:next_j])
        i, j, next_i, next_j = i + start, j + start, next_i - end, next_j - end
        for a, b in _alike(before[i:next_i], after[j:next_j]):
            yield a if a == _NONE else i + a, b if b == _NONE else j + b


def _in_order(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The most of these pairs whose second numbers rise too. The others have moved."""
    ends: list[int] = []
    chains: list[tuple[tuple[int, int], int | None]] = []
    last: list[int] = []
    for number, pair in enumerate(pairs):
        at = bisect_left(ends, pair[1])
        ends[at : at + 1], last[at : at + 1] = [pair[1]], [number]
        chains.append((pair, last[at - 1] if at else None))
    found = []
    number = last[-1] if last else None
    while number is not None:
        pair, number = chains[number]
        found.append(pair)
    return found[::-1]


def _alike(before: list[object], after: list[object]) -> list[tuple[int, int]]:
    """Pair the items that have the most in common, without changing their order."""
    if not (before and after) or len(before) * len(after) > _CELLS:
        # shortcut: by their place if there are too many, so that a request never waits
        # for seconds. The parts are still right, but can be more than needed.
        numbers = range(len(before)), range(len(after))
        return list(zip_longest(*numbers, fillvalue=_NONE))
    old, new = [_leaves(item) for item in before], [_leaves(item) for item in after]
    # What the pairs from here to the ends have in common at most.
    best = [[0] * (len(new) + 1) for _ in range(len(old) + 1)]
    for i in reversed(range(len(old))):
        for j in reversed(range(len(new))):
            common = sum(len(str(leaf[1])) for leaf in old[i] & new[j])
            # One more, so that also two without anything in common are a pair.
            pair = 1 + common + best[i + 1][j + 1]
            best[i][j] = max(pair, best[i + 1][j], best[i][j + 1])
    found = []
    i = j = 0
    while i < len(old) and j < len(new):
        if best[i][j] == best[i + 1][j]:
            found.append((i, _NONE))
            i += 1
        elif best[i][j] == best[i][j + 1]:
            found.append((_NONE, j))
            j += 1
        else:
            found.append((i, j))
            i, j = i + 1, j + 1
    found += [(i, _NONE) for i in range(i, len(old))]
    return found + [(_NONE, j) for j in range(j, len(new))]


def _leaves(value: object, name: str = "") -> set[tuple[str, object]]:
    if isinstance(value, dict):
        return {leaf for key in value for leaf in _leaves(value[key], key)}
    if isinstance(value, list):
        return {leaf for item in value for leaf in _leaves(item, name)}
    return {(name, value)}


def _type(item: object) -> object:
    """Blocks of another type have nothing to compare."""
    return item.get("type") if isinstance(item, dict) else None


def _text(value: object) -> str:
    # As JSON, because in Python True equals 1.
    return json.dumps(value, sort_keys=True)


def _light[T](value: T) -> T:
    """A copy with the type, size and hash of each image instead of its base64."""
    copy: object = value
    if isinstance(value, str) and ";base64," in value:
        copy = _DATA_URL.sub(lambda found: _described(found[1], found[2]), value)
    elif isinstance(value, list):
        copy = [_light(item) for item in value]
    elif isinstance(value, dict):
        copy = {key: _light(item) for key, item in value.items()}
        # The names of pi, of Anthropic and of Google.
        names = ("mimeType", "media_type", "mime_type")
        kind = next((str(value[name]) for name in names if name in value), "image")
        if value.get("type") == "image" or kind.startswith("image/"):
            data = value.get("data")
            # Not twice: base64 has no bracket.
            if isinstance(data, str) and not data.startswith("["):
                copy["data"] = _described(kind, data)
    return cast(T, copy)


def _described(kind: str, data: str) -> str:
    try:
        content = base64.b64decode(data)
    except ValueError:
        content = data.encode("utf-8", "replace")
    digest = hashlib.sha256(content).hexdigest()
    return f"[{kind}, {len(content)} bytes, sha256 {digest}]"
