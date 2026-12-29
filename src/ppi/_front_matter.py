"""The fields at the top of Markdown files, such as those of skills and sub-agents."""

import json
import re
from collections.abc import Collection
from itertools import dropwhile
from textwrap import dedent

# shortcut: the part of YAML that texts, counts and lists of names in such files use. Take a YAML
# library when a field that ppi reads needs more.

type Field = str | bool | int | list[str] | None
"""None for a value of any other kind, such as 1.5 or a nested list."""

MAX_LENGTH = 64_000
"""Of all fields together. They are read while everything else waits."""

_ITEM = re.compile(r"""(["']?)([\w.:/-]+)\1""")
_BLOCK = re.compile(r"([|>])(?:([+-])?([1-9])?|([1-9])([+-]))[ \t]*(?:#.*)?")
_DOUBLE = re.compile(r'("(?:[^"\\]|\\.)*")[ \t]*(?:#.*)?', re.DOTALL)
_SINGLE = re.compile(r"'((?:[^']|'')*)'[ \t]*(?:#.*)?", re.DOTALL)
_COMMENT = re.compile(r"(?<![^ \t])#.*")
_BOOL = re.compile(r"(true|True|TRUE)|false|False|FALSE")
_NO_TEXT = re.compile(
    r"~|null|Null|NULL|0o[0-7]+|0x[0-9a-fA-F]+|[+-]?(\.inf|\.Inf|\.INF)|\.nan|\.NaN|\.NAN|"
    r"[+-]?(\.[0-9]+|[0-9]+(\.[0-9]*)?)([eE][+-]?[0-9]+)?"
)


def split_front_matter(
    text: str, names: Collection[str]
) -> tuple[dict[str, Field], str]:
    """The fields with these names, and the text below. Raises ValueError if one is wrong.

    As the others are skipped, they can have any YAML.
    """
    text = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    end = text.find("\n---", 3) if text.startswith("---") else -1
    if end < 0:
        return {}, text
    if end > MAX_LENGTH:
        raise ValueError(f"its front matter is larger than {MAX_LENGTH // 1000} KB")
    lines = dedent(text[4:end]).removesuffix("\n").split("\n")
    return _fields(lines, names), text[end + 4 :].strip()


def _fields(lines: list[str], names: Collection[str]) -> dict[str, Field]:
    listed = "|".join(map(re.escape, names))
    pattern = rf"""(["']?)({listed})\1[ \t]*:(?:[ \t]+(.*))?"""
    fields: dict[str, Field] = {}
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if not (match := re.fullmatch(pattern, line.rstrip())):
            continue
        key, value = match[2], match[3] or ""
        start = index
        while index < len(lines) and (
            not lines[index].strip()
            or lines[index][0] in " \t"
            # The items of a list need no indentation.
            or (not value and re.match(r"-(\s|$)", lines[index]))
        ):
            index += 1
        if key in fields:
            raise ValueError(f"its front matter has the field {key!r} twice")
        try:
            fields[key] = _value(value, lines[start:index])
            rest = (line for line in lines[index:] if line.strip() and line[0] != "#")
            if not re.match(r"[^ \t].*:", line := next(rest, "next:")):
                raise ValueError(
                    f"is followed by {line[:80]!r}, which is no field. If that is part of "
                    "the text, put all of it in quotes on one line"
                )
        except ValueError as error:
            raise ValueError(f"the field {key!r} of its front matter {error}") from None
    return fields


def _value(first: str, more: list[str]) -> Field:
    """`more` are the lines that belong to it, with their indentation."""
    if not first or first.startswith("#"):
        more = list(dropwhile(lambda line: not _COMMENT.sub("", line).strip(), more))
        if not more:
            return None
        first, more = more[0].strip(), more[1:]
    if first[0] == "{":
        return None
    if first[0] == "[" or re.match(r"-(\s|$)", first):
        return _list([first, *more])
    if first[0] in "|>":
        return _block(first, more)
    if first[0] in "\"'":
        text = _fold([first.strip(), *(line.strip() for line in more)])
        if match := _DOUBLE.fullmatch(text):
            try:
                return json.loads(match[1], strict=False)
            except ValueError:
                raise ValueError(
                    "has a backslash that cannot be read. Write it twice, or use "
                    "single quotes"
                ) from None
        if match := _SINGLE.fullmatch(text):
            return match[1].replace("''", "'")
        raise ValueError(
            "has a quote that does not end, or text after it. Put all of it in quotes"
        )
    text = _fold([_COMMENT.sub("", line).strip() for line in (first, *more)])
    if text[:1] in tuple("&*!%@`,]}") or re.search(r":(\s|$)", text):
        raise ValueError(
            'has a colon or another character that needs quotes. Write it as "..."'
        )
    if match := _BOOL.fullmatch(text):
        return match[1] is not None
    if re.fullmatch("0|[1-9][0-9]{0,8}", text):
        return int(text)
    return None if _NO_TEXT.fullmatch(text) else text


def _list(lines: list[str]) -> list[str] | None:
    """The names in `[a, b]`, or in lines that begin with a dash."""
    lines = [_COMMENT.sub("", line).strip() for line in lines]
    text = " ".join(filter(None, lines))
    if text[0] == "[":
        if text[-1] != "]":
            return None
        items = text[1:-1].split(",")
        if not items[-1].strip():
            items.pop()
    else:
        items = re.split(r"(?:^| )-(?= |$)", text)[1:]
    matches = [_ITEM.fullmatch(item.strip()) for item in items]
    names = [match[2] for match in matches if match]
    return names if len(names) == len(matches) else None


def _block(header: str, lines: list[str]) -> str:
    """The text below a `|`, which keeps its lines, or a `>`, which joins them."""
    if not (match := _BLOCK.fullmatch(header)):
        raise ValueError(f"begins with {header[0]!r}. Put it in quotes")
    texts = [line for line in lines if line.strip()]
    size = match[3] or match[4]
    indent = (
        int(size) if size else len(texts[0]) - len(texts[0].lstrip(" ")) if texts else 0
    )
    if any(line[:indent].strip() for line in texts):
        raise ValueError(
            "has lines with less indentation than the first one. Indent all lines alike"
        )
    lines = [line[indent:] if line.strip() else "" for line in lines]
    end = len(lines)
    while end and not lines[end - 1]:
        end -= 1
    text = "\n".join(lines[:end]) if match[1] == "|" else _fold(lines[:end])
    match match[2] or match[5]:
        case "-":
            return text
        case "+":
            return text + "\n" * (len(lines) - end + bool(end))
    return text + "\n" * bool(end)


def _fold(lines: list[str]) -> str:
    """Join them, where an empty line is a line break, and indented ones stay."""
    text = ""
    breaks = 0
    before = ""
    for number, line in enumerate(lines):
        if number:
            breaks += 1
        if not line:
            continue
        if text:
            if line[0] in " \t" or before.startswith((" ", "\t")):
                text += "\n" * breaks
            else:
                text += "\n" * (breaks - 1) or " "
        else:
            text = "\n" * breaks
        text += line
        before, breaks = line, 0
    return text
