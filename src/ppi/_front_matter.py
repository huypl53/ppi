"""The fields at the top of the Markdown files of skills and prompt templates."""

import json
import re

# shortcut: the part of YAML that such files use, where a list or a mapping only counts as
# "not a text". Take a YAML library when a field that ppi reads needs more.

_KEY = re.compile(r"([^\s:#\[{-][^:]*?)[ \t]*:(?:[ \t]+(.*))?")
_BLOCK = re.compile(r"([|>])(?:([+-])?([1-9])?|([1-9])([+-]))[ \t]*(?:#.*)?")
_DOUBLE = re.compile(r'("(?:[^"\\]|\\.)*")[ \t]*(?:#.*)?', re.DOTALL)
_SINGLE = re.compile(r"'((?:[^']|'')*)'[ \t]*(?:#.*)?", re.DOTALL)
_COMMENT = re.compile(r"(?:^|[ \t]+)#.*")
_BOOL = re.compile(r"(true|True|TRUE)|false|False|FALSE")
_NO_TEXT = re.compile(
    r"~|null|Null|NULL|0o[0-7]+|0x[0-9a-fA-F]+|[+-]?(\.inf|\.Inf|\.INF)|\.nan|\.NaN|\.NAN|"
    r"[+-]?(\.[0-9]+|[0-9]+(\.[0-9]*)?)([eE][+-]?[0-9]+)?"
)


def split_front_matter(text: str) -> tuple[dict[str, str | bool], str]:
    """The fields and the text below them. Raises ValueError if they cannot be read.

    Fields that are no text, true or false are left out.
    """
    text = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    end = text.find("\n---", 3) if text.startswith("---") else -1
    if end < 0:
        return {}, text
    return _fields(text[4:end].removesuffix("\n").split("\n")), text[end + 4 :].strip()


def _fields(lines: list[str]) -> dict[str, str | bool]:
    fields: dict[str, str | bool | None] = {}
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if not line.strip() or line.startswith("#"):
            continue
        if not (match := _KEY.fullmatch(line.rstrip())):
            raise ValueError(
                f"its front matter has the line {line[:80]!r}, which is not a field like "
                '"name: value"'
            )
        key, value = match[1].strip("\"'"), match[2] or ""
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
        except ValueError as error:
            raise ValueError(f"the field {key!r} of its front matter {error}") from None
    return {name: value for name, value in fields.items() if value is not None}


def _value(first: str, more: list[str]) -> str | bool | None:
    """`more` are the lines that belong to it, with their indentation."""
    if not first or first.startswith("#"):
        while more and not _COMMENT.sub("", more[0]).strip():
            more = more[1:]
        if not more:
            return None
        first, more = more[0].strip(), more[1:]
        if re.match(r"-(\s|$)", first) or _KEY.fullmatch(first):
            return None
    if first[0] in "[{":
        return None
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
    return None if _NO_TEXT.fullmatch(text) else text


def _block(header: str, lines: list[str]) -> str:
    """The text below a `|`, which keeps its lines, or a `>`, which joins them."""
    if not (match := _BLOCK.fullmatch(header)):
        raise ValueError(f"begins with {header[0]!r}. Put it in quotes")
    texts = [line for line in lines if line.strip()]
    size = match[3] or match[4]
    indent = (
        int(size) if size else len(texts[0]) - len(texts[0].lstrip(" ")) if texts else 0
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
