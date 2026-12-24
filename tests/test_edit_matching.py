"""Unit tests, because these rules are hard to pin down through a conversation."""

import pytest

from ppi._changes import apply_edits


def edit(content: str, *edits: tuple[str, str]) -> str:
    pairs = [{"oldText": old, "newText": new} for old, new in edits]
    return apply_edits(content, pairs, "a.txt")[0]


def test_edits_are_matched_against_the_original_in_any_order() -> None:
    assert edit("a\nb\nc\n", ("c", "a"), ("a", "b\nb"), ("b\n", "")) == "b\nb\na\n"


@pytest.mark.parametrize(
    ("content", "edits", "message"),
    [
        ("a\n", [("b", "c")], "Could not find the exact text in a.txt."),
        ("a\n", [("a", "b"), ("c", "d")], "Could not find edits[1] in a.txt."),
        ("a a\n", [("a", "b")], "Found at least 2 occurrences of the text in a.txt."),
        (
            "a b b\n",
            [("a", "c"), ("b", "c")],
            "Found at least 2 occurrences of edits[1] in",
        ),
        ("}\n}\n}\n", [("}\n}\n", "}\n")], "Found at least 2 occurrences"),
        ('“a”\n"a"\n', [('"a"', "b")], "Found at least 2 occurrences"),
        ("a\n", [("", "b")], "oldText must not be empty in a.txt."),
        ("a\n", [("a", "b"), ("", "b")], "edits[1].oldText must not be empty"),
        ("a\n", [("a", "a")], "No changes made to a.txt."),
        ("a\r\n", [("a\n", "a\r\n")], "No changes made to a.txt."),
        ("abc\n", [("bc", "x"), ("ab", "y")], "edits[1] and edits[0] overlap in"),
        # Only the spaces at the end of a line may differ.
        ("foobar\n", [("foo  ", "x")], "Could not find the exact text"),
        ("a\n", [("  ", "x")], "Could not find the exact text"),
    ],
)
def test_edit_that_is_not_clear_is_refused(
    content: str, edits: list[tuple[str, str]], message: str
) -> None:
    with pytest.raises(ValueError) as error:
        edit(content, *edits)
    assert message in str(error.value)


@pytest.mark.parametrize(
    ("content", "old", "new", "expected"),
    [
        ("a\r\nb\r\n", "a\nb", "x\ny\nz", "x\r\ny\r\nz\r\n"),
        ("a\nb\n", "a\r\nb", "x\r\ny", "x\ny\n"),
        ("a\r\nb", "b", "x\ny", "a\r\nx\r\ny"),
        ("a\r\nb\nc\r\nd\n", "b", "x\ny", "a\r\nx\ny\nc\r\nd\n"),
        ("a\r\nb\nc\r\nd\n", "c", "x\ny", "a\r\nb\nx\r\ny\r\nd\n"),
        ("a\rb\rc", "b", "x\ny", "a\rx\ry\rc"),
        # A return inside a line is no line ending, so the new line gets a plain one.
        ("a\rb\nc\n", "b", "x\ny", "a\rx\ny\nc\n"),
        # The two line breaks around the deleted text stay two.
        ("a\rb\n", "b", "", "a\r\n\n"),
        ("a\r\nb\r\nc\r\n", "b\n", "", "a\r\nc\r\n"),
    ],
)
def test_line_endings_are_kept(content: str, old: str, new: str, expected: str) -> None:
    assert edit(content, (old, new)) == expected


@pytest.mark.parametrize(
    ("content", "old", "new", "expected"),
    [
        ("say “hi” – now\n", 'say "hi" - now', "x", "x\n"),
        ("a\u00a0b\n", "a b", "x", "x\n"),
        ("a  \nb\t\nc\n", "a\nb\n", "x\n", "x\nc\n"),
        ("a\nb\n", "a \nb  ", "x", "x\n"),
        # As in pi, the lines that matched are normalized as a whole, and no others.
        ("‘q’  \r\n‘a’ b  \r\n‘z’  \r\n", "'a'", "x", "‘q’  \r\nx b\r\n‘z’  \r\n"),
        ("a\n‘b’\n   ", "'b'", "x", "a\nx\n   "),
    ],
)
def test_typographic_differences_still_match(
    content: str, old: str, new: str, expected: str
) -> None:
    assert edit(content, (old, new)) == expected


def test_exact_and_loose_matches_work_in_one_call() -> None:
    content = "a  \n‘b’\nc  \n"
    assert edit(content, ("'b'", "x"), ("a  \n", "y\n")) == "y\nx\nc  \n"


QUOTE = ('"q"', "z")
"""An edit that only matches loosely."""


@pytest.mark.parametrize(
    ("content", "edit_", "expected"),
    [
        ("a\u00a0b\na \n", ("a ", "X"), "a\u00a0b\nX\n"),
        ("a b  \n", ("b", "x"), "a x  \n"),
        ("a b\na \n", ("a ", "X"), None),
        # One exact match, and one that is only loose, are two.
        ("a b\na\n", ("a ", "X"), None),
        ("a b a\n", ("a ", "X"), None),
        ("‘a’ 'a'\n", ("'a'", "X"), None),
    ],
)
def test_an_edit_does_not_depend_on_the_others(
    content: str, edit_: tuple[str, str], expected: str | None
) -> None:
    for before, after in (("", "“q”\n"), ("“q”\n", ""), ("", "")):
        whole = before + content + after
        edits = [edit_, QUOTE] if before or after else [edit_]
        if expected is None:
            with pytest.raises(ValueError, match="Found at least 2 occurrences of"):
                edit(whole, *edits)
        else:
            quoted = [part.replace("“q”", "z") for part in (before, after)]
            assert edit(whole, *edits) == quoted[0] + expected + quoted[1]


def test_exact_and_loose_matches_can_share_a_line() -> None:
    # The line is normalized, which moves the text of the exact edit.
    content = "ﬁ “q” ’ b c  \n"
    assert edit(content, ("’ b", "X"), QUOTE, ("  ", "!")) == "fi z X c!\n"


@pytest.mark.timeout(5)
@pytest.mark.parametrize("end", ["", "b", " ", "’"])
def test_long_repetitive_text_is_searched_quickly(end: str) -> None:
    with pytest.raises(ValueError):
        edit("a" * 1_000_000 + "c", ("a" * 20_000 + end, "x"))


def test_spaces_alone_can_be_replaced() -> None:
    assert edit("a\n\tb\n", ("\t", "  ")) == "a\n  b\n"
