"""What `edit` tells the model when the old text is nearly in the file (#43)."""

import time
from pathlib import Path

import pytest
from fake_server import FakeServer, anthropic_reply, anthropic_tools
from test_cli import run

PLAIN = (
    "Could not find the exact text in code.py. The old text must match exactly "
    "including all whitespace and newlines."
)
CODE = "".join(
    f"def fun{i}(a, b):\n    total{i} = a + b * {i}\n    if total{i} > 10:\n"
    f"        return total{i}\n    return None\n\n\n"
    for i in range(30)
)


def edit(server: FakeServer, content: str, *olds: str) -> str:
    """Let the model edit `code.py` once, and return what it was told."""
    path = Path("code.py")
    path.write_bytes(content.encode())
    edits = [{"oldText": old, "newText": "NEW"} for old in olds]
    server.reply(*anthropic_tools(("edit", {"path": "code.py", "edits": edits})))
    server.reply(*anthropic_reply("Done"))
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (0, "Done\n"), result.stderr
    # What the model gets, in the request that follows the call.
    (told,) = server.requests[-1].body["messages"][-1]["content"]
    text = told["content"]
    if not isinstance(text, str):
        text = "".join(block["text"] for block in text)
    if told.get("is_error"):
        assert path.read_bytes() == content.encode()
    return text


def test_lines_that_a_formatter_broke(server: FakeServer) -> None:
    lines = "value = compute(\n    first_argument,\n    second_argument,\n)"
    told = edit(
        server, f"{CODE}{lines}\n", "value = compute(first_argument, second_argument)"
    )
    assert told.startswith(PLAIN)
    assert told.endswith(f"The file has at lines 211 to 214:\n{lines}")
    assert edit(server, f"{CODE}{lines}\n", lines).startswith("Successfully replaced 1")


def test_one_line_of_many_differs(server: FakeServer) -> None:
    old = "\n".join(CODE.split("\n")[70:82])
    told = edit(server, CODE, old.replace("b * 11", "b * 99"))
    assert (
        "at lines 71 to 82.\n"
        "Your text has:\n      total11 = a + b * 99\n"
        "The file has instead, at line 79:\n      total11 = a + b * 11\n"
    ) in told
    assert told.endswith(old)


def test_a_line_that_the_file_lacks(server: FakeServer) -> None:
    lines = CODE.split("\n")[70:82]
    told = edit(server, CODE, "\n".join([*lines[:3], "    # Gone", *lines[3:]]))
    assert (
        "Your text has:\n      # Gone\nThe file has instead, at line 74: nothing"
        in told
    )


@pytest.mark.parametrize(
    ("content", "old", "named"),
    [
        ('MARK = "ab\x04cd"\n', 'MARK = "abcd"', '  MARK = "ab\\x04cd"\n'),
        ("if q:\n\tgive(q)\n", "if q:\n    give(q)\n", "  \\tgive(q)\n"),
    ],
    ids=["control character", "tab"],
)
def test_what_cannot_be_seen_is_named(
    server: FakeServer, content: str, old: str, named: str
) -> None:
    told = edit(server, CODE + content, old)
    assert named in told
    # As it is, so that it can be sent back.
    assert told.endswith(content.rstrip("\n"))


def test_the_nearest_text_is_there_twice(server: FakeServer) -> None:
    code = "".join(
        f"def {name}(row):\n    total = row.price * row.count\n    log(total)\n\n"
        for name in ("buy", "sell")
    )
    old = "    total = row.price * row.amount\n    log(total)"
    told = edit(server, code, old)
    assert "The most similar text is at lines 2 to 3.\n" in told
    assert "The same is also at line 6, so check which one you mean.\n" in told
    # With the line that tells them apart, there is only one.
    told = edit(server, code, f"def sell(row):\n{old}")
    assert "The most similar text is at lines 5 to 7.\n" in told
    assert "also" not in told


def test_the_hint_is_for_the_edit_that_failed(server: FakeServer) -> None:
    told = edit(server, CODE, "def fun3(a, b):", "    total5 = a - b * 5")
    assert told.startswith("Could not find edits[1] in code.py.")
    assert told.endswith("The file has at line 37:\n    total5 = a + b * 5")


@pytest.mark.parametrize(
    "old",
    [
        "SELECT name FROM users WHERE id = 7;",
        "return the None if a\nor b is not def",
        "rum",
        "\n\n\n\n",
    ],
)
def test_nothing_is_like_it(server: FakeServer, old: str) -> None:
    assert edit(server, CODE, old) == PLAIN


def test_a_text_that_is_there_twice(server: FakeServer) -> None:
    told = edit(server, CODE, "    return None\n")
    assert told.startswith("Found at least 2 occurrences of the text in code.py.")
    assert "similar" not in told


def test_a_large_file(server: FakeServer) -> None:
    lines = [
        f"    result_{i} = compute(value_{i}, {i})  # some text" for i in range(95_000)
    ]
    old = "\n".join([*lines[50_000:50_100], "oops", *lines[50_101:50_200]])
    began = time.monotonic()
    told = edit(server, "\n".join(lines), old)
    # Far more than it takes, as CI can be slow.
    assert time.monotonic() - began < 10
    assert "Your text has:\n  oops\nThe file has instead, at line 50101:\n" in told
    assert len(told.encode()) < 5_000
    assert told.count("result_") <= 40
