"""Shows the model which place in a file is most like a text that is not in it."""

import re
from collections import Counter
from collections.abc import Sequence
from difflib import SequenceMatcher
from itertools import accumulate
from os.path import commonprefix

_TOKEN = re.compile(r"\w+|[^\w\s]")
_UNSEEN = re.compile("[\x00-\x08\x0b-\x1f\x7f\xad\u200b-\u200f\u2060\ufeff]")
"""Characters that are left out of the comparison, because they split words unseen."""

LIKE = 0.6
"""The part of the tokens that both texts must share. A wrong hint costs more than none."""

MAX_FILE = 10_000_000
MAX_AROUND = 100_000
MAX_TOKENS = 5_000
"""Beyond these sizes, in characters and tokens, the search would take too long."""

# Together at most 40 lines and 4 KB of the file.
MAX_LINES, MAX_BYTES = 28, 2_500
MAX_DIFFERENCES, MAX_SIDE, MAX_WIDTH = 4, 3, 120


def nearest(lines: Sequence[str], loose: Sequence[str], old: Sequence[str]) -> str:
    """The lines most like the old ones and what is different, or nothing.

    `loose` and `old` are without what does not matter for a match, `lines` as they are.
    """
    place = _find(loose, old)
    if not place:
        return ""
    first, last = place
    there, old = list(loose[first : last + 1]), list(old)
    if len(old) > 1 and not old[-1]:
        # The line break that ends the last line.
        old.pop()
    # The old text may begin and end within a line.
    if there[0].endswith(old[0]):
        old[0] = there[0]
    if there[-1].startswith(old[-1]):
        old[-1] = there[-1]

    differences: list[str] = []
    start = first
    matcher = SequenceMatcher(None, old, there, autojunk=False)
    changed = [code for code in matcher.get_opcodes() if code[0] != "equal"]
    for _, i, i_end, j, j_end in changed[:MAX_DIFFERENCES]:
        had, has = old[i:i_end], there[j:j_end]
        # Of a long line, the part where the two begin to differ.
        begin = max(0, len(commonprefix([had[0], has[0]])) - 60) if had and has else 0
        differences += [
            f"Your text has:{_side(had, begin)}",
            f"The file has instead, at line {first + j + 1}:{_side(has, begin)}",
        ]
    if changed:
        start = first + max(0, changed[0][3] - 2)
    if len(changed) > MAX_DIFFERENCES:
        differences.append(f"{len(changed) - MAX_DIFFERENCES} more differences.")
    if not changed:
        differences.append("Only the line breaks at its beginning or end differ.")

    if last - first < MAX_LINES and _size(lines[first : last + 1]) <= MAX_BYTES:
        start = first
    shown: list[str] = []
    for line in lines[start : min(last + 1, start + MAX_LINES)]:
        if _size([*shown, line]) > MAX_BYTES:
            break
        shown.append(line)
    text = [
        f"\nThe most similar text is at {_lines(first, last)}.",
        *differences,
    ]
    # Whole lines only, hence the line breaks around.
    everything = "\n".join(["", *loose, ""])
    same = "\n".join(["", *loose[first : last + 1], ""])
    begin = len("\n".join(["", *loose[:first]]))
    for at in (everything.find(same), everything.find(same, begin + 1)):
        if at >= 0 and at != begin:
            number = everything.count("\n", 0, at) + 1
            text.append(
                f"The same is also at line {number}, so check which one you mean."
            )
            break
    if shown:
        where = _lines(start, start + len(shown) - 1)
        text += [f"The file has at {where}:", *shown]
    return "\n".join(text)


def _lines(first: int, last: int) -> str:
    return f"line {first + 1}" if first == last else f"lines {first + 1} to {last + 1}"


def _size(lines: Sequence[str]) -> int:
    return len("\n".join(lines).encode(errors="replace"))


def _side(lines: Sequence[str], begin: int) -> str:
    if not lines:
        return " nothing"
    shown = [
        "\n  "
        + ("…" if begin else "")
        # `isprintable` is false for a tab and for control characters, but not a space.
        + "".join(
            c if c.isprintable() else repr(c)[1:-1]
            for c in line[begin : begin + MAX_WIDTH]
        )
        + ("…" if len(line) > begin + MAX_WIDTH else "")
        if line
        else "\n  (an empty line)"
        for line in lines[:MAX_SIDE]
    ]
    more = len(lines) - MAX_SIDE
    return "".join(shown) + (f"\n  and {more} more" if more > 0 else "")


def _find(loose: Sequence[str], old: Sequence[str]) -> tuple[int, int] | None:
    """The first and the last line of the most similar text.

    Tokens are compared, and not lines, because a formatter breaks lines elsewhere.
    """
    text = "\n".join(loose)
    if len(text) > MAX_FILE:
        return None
    wanted = _TOKEN.findall(_UNSEEN.sub("", "\n".join(old)))
    if len(wanted) > MAX_TOKENS:
        return None
    words = {token for token in wanted if token[0].isalnum() or token[0] == "_"}
    clean = _UNSEEN.sub("", text).split("\n")

    # The place is where the words are that are rare in the file.
    count: Counter[str] = Counter()
    held: dict[str, set[str]] = {}
    for line, times in Counter(clean).items():
        if found := words.intersection(_TOKEN.findall(line)):
            held[line] = found
            for word in found:
                count[word] += times
    if not count:
        return None
    weight = {line: sum(1 / count[word] for word in held[line]) for line in held}
    sums = [0.0, *accumulate(weight.get(line, 0.0) for line in clean)]
    size = min(len(old), len(clean))
    # Rounded, so that of equal places the first one wins.
    totals = [
        round(end - begin, 9) for begin, end in zip(sums, sums[size:], strict=False)
    ]
    best = totals.index(max(totals))
    margin = 10 + size // 2
    around = range(max(0, best - margin), min(len(clean), best + size + margin))
    if sum(len(clean[number]) for number in around) > MAX_AROUND:
        return None
    tokens = [(token, n) for n in around for token in _TOKEN.findall(clean[n])]

    matcher = SequenceMatcher(None, [token for token, _ in tokens], wanted)
    shared = [False] * len(tokens)
    for block in matcher.get_matching_blocks():
        shared[block.a : block.a + block.size] = [True] * block.size
    # The run that holds the most of the shared tokens and the fewest others.
    top, run, begin, end, start = 0.0, 0.0, 0, 0, 0
    for index, is_shared in enumerate(shared):
        if run <= 0:
            run, start = 0.0, index
        run += 1 if is_shared else -0.5
        if run > top:
            top, begin, end = run, start, index + 1
    if 2 * sum(shared[begin:end]) < LIKE * (len(wanted) + end - begin):
        return None
    return tokens[begin][1], tokens[end - 1][1]
