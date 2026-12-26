"""Completing file names in a conversation: the search after `@`, and Tab."""

import os
import subprocess
import time
import unicodedata
from pathlib import Path

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply
from test_choose_model import BACKSPACE, CTRL_U, DOWN, LEFT, UP, menu
from test_interactive import CTRL_C, CTRL_D, Window, asked, opened

MORE = "There are more. Type more of the path to see them."


def create(*paths: str) -> None:
    for path in paths:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("x", encoding="utf-8")


def git(*args: str) -> None:
    subprocess.run(["git", *args], check=True, capture_output=True)


def paste(window: Window, text: str) -> None:
    window.type(f"\x1b[200~{text}\x1b[201~")


def wait_for_menu(window: Window, *wanted: str) -> None:
    window.wait(lambda _: menu(window) == [*wanted])


def test_search_finds_a_file_by_parts_of_its_path(server: FakeServer) -> None:
    create("src/ppi/interactive.py", "src/ppi/cli.py", "docs/internals.md")
    server.reply(*anthropic_reply("Fine"))
    server.reply(*anthropic_reply("Good"))
    with opened() as window:
        window.type("look at @inter")
        wait_for_menu(window, "docs/internals.md", "src/ppi/interactive.py")
        window.type("a")
        wait_for_menu(window, "src/ppi/interactive.py")
        window.type("\r")
        window.wait("> look at src/ppi/interactive.py\n")
        assert menu(window) == []
        # The parts can be in any order, and in any case.
        window.type(" and @CLI/src")
        wait_for_menu(window, "src/ppi/cli.py")
        window.type("\t")
        window.wait("> look at src/ppi/interactive.py and src/ppi/cli.py\n")
        window.wait_until_idle()
        assert server.requests == []
        window.type("\r")
        window.wait("Fine")
        window.wait_until_idle()
        # All at once, so that Tab comes before the menu.
        window.type("@interac\t")
        window.wait("\n> src/ppi/interactive.py\n")
        window.type("\r")
        window.wait("Good")
    assert asked(server) == [
        "look at src/ppi/interactive.py and src/ppi/cli.py",
        "src/ppi/interactive.py",
    ]


def test_arrows_choose_in_the_menu(server: FakeServer) -> None:
    create("one.py", "one.txt")
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.type("@on")
        wait_for_menu(window, "one.py", "one.txt")
        window.type(DOWN)
        window.wait("> one.txt\n")
        window.type(UP)
        window.wait("> one.py\n")
        window.type(DOWN + "\r")
        window.wait(lambda _: "> one.txt\n" in window.text and not menu(window))
        window.type("\r")
        window.wait("Fine")
    assert asked(server) == ["one.txt"]


def test_search_goes_on_in_a_chosen_directory(server: FakeServer) -> None:
    create("my src/deep/other.py", "my src/main.py", "main.txt")
    server.reply(*anthropic_reply("Fine"))
    server.reply(*anthropic_reply("Good"))
    with opened() as window:
        window.type("see @src")
        window.wait(lambda _: "my src/" in menu(window))
        window.type("\r")
        window.wait('> see "my src/"\n')
        wait_for_menu(window, "my src/deep/", "my src/main.py", "my src/deep/other.py")
        window.type("mai")
        wait_for_menu(window, "my src/main.py")
        window.type(BACKSPACE * 3 + "de")
        window.wait(lambda _: menu(window)[:1] == ["my src/deep/"])
        window.type("\r")
        window.wait('> see "my src/deep/"\n')
        wait_for_menu(window, "my src/deep/other.py")
        window.type("o\r")
        # Enter came before the menu.
        window.wait("Fine")
        window.wait_until_idle()
        window.type("see @src")
        window.wait(lambda _: "my src/" in menu(window))
        window.type("\r")
        wait_for_menu(window, "my src/deep/", "my src/main.py", "my src/deep/other.py")
        # Nothing is typed that could be a name, so the directory itself is meant.
        window.type("\r")
        window.wait("Good")
    assert asked(server) == ['see "my src/deep/"o', 'see "my src/"']


def test_what_git_ignores_is_left_out(server: FakeServer) -> None:
    git("init")
    create("a/target.py", "a/target.log", ".github/target.yml", "gone/target.py")
    create("build/target.py", "nested/target.md")
    Path(".gitignore").write_text("*.log\nbuild/\n", encoding="utf-8")
    git("add", "gone", ".github")
    Path("gone/target.py").unlink()
    git("-C", "nested", "init")
    with opened() as window:
        window.type("@target")
        wait_for_menu(window, "a/target.py", ".github/target.yml")
        window.type(CTRL_U + "@hooks")
        window.wait("> @hooks")
        window.type(CTRL_U + "@nested")
        wait_for_menu(window, "nested/")
        window.type("\r")
        wait_for_menu(window, "nested/target.md")
        # Tab completes all that is there.
        window.type(CTRL_U + "in build/tar\t")
        window.wait("> in build/target.py\n")


def test_without_git_hidden_directories_are_left_out(server: FakeServer) -> None:
    create(".venv/target.py", "a/target.py", "a/.target")
    with opened() as window:
        window.type("@target")
        wait_for_menu(window, "a/target.py", "a/.target")


def test_tab_completes_a_path(server: FakeServer, tmp_path: Path) -> None:
    home = tmp_path / "home"
    create("src/ppi/cli.py", "src/pages.md", ".hidden", str(home / "My notes" / "x.md"))
    create(str(tmp_path / "beside.txt"))
    server.reply(*anthropic_reply("Fine"))
    with opened(columns=200) as window:
        for typed, completed in {
            "see src/pp": "see src/ppi/",
            "see src/PP": "see src/ppi/",
            "see ../bes": "see ../beside.txt",
            "see ~/My": 'see "~/My notes/"',
            'see "~/My no': 'see "~/My notes/"',
            f"{tmp_path}/bes": f"{tmp_path}/beside.txt",
            "see .hi": "see .hidden",
            "see ..": "see ../",
            "see nothing": "see nothing",
        }.items():
            window.type(typed + "\t")
            window.wait(f"\n> {completed}\n")
            window.type(CTRL_U)
            window.wait("\n>\n")
        # Again in the directory, also after its quotes.
        window.type("see ~/My\t")
        window.wait('> see "~/My notes/"\n')
        window.type("\t")
        window.wait('> see "~/My notes/x.md"\n')
        window.type(CTRL_U + "see src/p\t")
        wait_for_menu(window, "src/pages.md", "src/ppi/")
        window.type("\t")
        window.wait(lambda _: "> see src/pages.md\n" in window.text)
        assert menu(window) == []
        window.type("\r")
        window.wait("Fine")
    assert asked(server) == ["see src/pages.md"]


def test_word_around_the_cursor_is_replaced(server: FakeServer) -> None:
    create("interactive.py")
    with opened() as window:
        window.type("see @intractive now" + LEFT * 11 + "e")
        wait_for_menu(window, "interactive.py")
        window.type("\r")
        window.wait("> see interactive.py now\n")


@pytest.mark.parametrize(
    "text",
    [
        "mail a@b.com",
        "@ property",
        "class A:\n    @property",
        "@property\ndef x(): ...\n@property",
        "@nothing",
        "@",
    ],
)
def test_other_uses_of_the_sign_are_sent(server: FakeServer, text: str) -> None:
    create("property.py", "b.com")
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        if "\n" in text:
            paste(window, text)
        else:
            window.type(text)
        window.wait(text.rpartition("\n")[2])
        # A menu would be there by now.
        with pytest.raises(AssertionError):
            window.wait(lambda _: "property.py" in window.text and text != "@", 0.7)
        window.type("\r")
        window.wait("Fine")
    assert asked(server) == [text]


def test_late_menu_does_not_replace_what_came_after(server: FakeServer) -> None:
    create("inter.py")
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.type("@inter\r")
        window.wait("Fine")
        assert "\n>\nanthropic/" in window.wait_until_idle()
        window.type("@inter" + UP)
        window.wait(lambda text: text.count("> @inter\n") == 2)
        assert menu(window) == []
    assert asked(server) == ["@inter"]


def test_odd_names_do_not_break_the_screen(server: FakeServer) -> None:
    names = [
        "odd with spaces.txt",
        "odd \x1b[31mred\x1b[2J.txt",
        "odd\nline.txt",
        'odd "quoted".txt',
        "odd-" + unicodedata.normalize("NFD", "tiếng") + "-日本.txt",
        "odd-" + "long/" * 40 + "end.txt",
    ]
    create(*names)
    server.reply(*anthropic_reply("Fine"))
    with opened(columns=60) as window:
        window.type("@odd/txt")
        window.wait(lambda _: len(menu(window)) == 6)
        shown = "\n".join(menu(window))
        for name in (
            "odd with spaces.txt",
            "odd red?[2J.txt",
            "odd line.txt",
            "日本.txt",
        ):
            assert name in shown
        assert "long/end.txt" in shown
        window.type("/line")
        wait_for_menu(window, "odd line.txt")
        window.type("\r")
        window.wait('> "odd\n')
        window.type(" @quoted")
        # The second line of the draft comes before the menu.
        window.wait(lambda _: menu(window)[1:] == ['odd "quoted".txt'])
        window.type("\r @red")
        window.wait(lambda _: menu(window)[1:] == ["odd red?[2J.txt"])
        window.type("\r @" + unicodedata.normalize("NFC", "tiếng"))
        window.wait(lambda _: "日本" in menu(window)[-1])
        window.type("\r")
        window.wait(lambda _: "日本" in window.text and "@" not in window.text)
        window.type("\r")
        window.wait("Fine")
    (text,) = asked(server)
    line, quoted, red, accents = names[2], names[3], names[1], names[4]
    expected = f'"{line}" \'{quoted}\' "{red}" {accents}'
    assert unicodedata.normalize("NFC", text) == unicodedata.normalize("NFC", expected)


def test_note_goes_with_the_menu(server: FakeServer) -> None:
    create(*(f"file{number}" for number in range(60)))
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        for typed in ("@file", "file\t"):
            # Ctrl-E, because Ctrl-U clears only what is left of the cursor.
            window.type("\x05" + CTRL_U + typed)
            window.wait(MORE)
            assert len(menu(window)) == 13
            window.type(LEFT)
            window.wait(lambda _: MORE not in window.text and not menu(window))
        window.type("\r")
        window.wait("Fine")
    assert asked(server) == ["file"]


def test_odd_directories_do_no_harm(server: FakeServer) -> None:
    create("a/target.py", "locked/target.py", "a/target.txt")
    Path("a/loop").symlink_to("..")
    Path("a/broken").symlink_to("nowhere")
    os.chmod("locked", 0)
    server.reply(*anthropic_reply("Fine"))
    try:
        with opened() as window:
            window.type("@target")
            wait_for_menu(window, "a/target.py", "a/target.txt")
            Path("a/target.py").unlink()
            window.type(".")
            wait_for_menu(window, "a/target.txt")
            Path("a/target.txt").unlink()
            window.type("\r")
            window.wait("> a/target.txt\n")
            window.type(CTRL_U + "@loo")
            wait_for_menu(window, "a/loop/")
            window.type("\rbroken")
            wait_for_menu(window, "a/loop/a/broken")
            window.type(CTRL_U + "locked/\t")
            window.wait("> locked/\n")
            window.type("\r")
            window.wait("Fine")
    finally:
        os.chmod("locked", 0o755)


@pytest.mark.parametrize("has_git", [True, False])
def test_typing_does_not_wait_in_a_large_directory(
    server: FakeServer, has_git: bool
) -> None:
    for folder in range(200):
        path = Path(f"part{folder}")
        path.mkdir()
        for number in range(500):
            os.close(os.open(path / f"file{number}.txt", os.O_CREAT))
    if has_git:
        git("init")
    server.reply(*anthropic_reply("Hel", Barrier()))
    slowest = 0.0
    with opened() as window:
        window.send("Go")
        window.wait("Hel")
        typed = "see @"
        window.type(typed)
        for key in "file499 @part7/file33":
            window.type(key)
            typed += key
            begun = time.monotonic()
            window.wait(f"\n> {typed}".rstrip(), 5)
            slowest = max(slowest, time.monotonic() - begun)
        window.wait(lambda _: "part7/file33.txt" in menu(window))
        window.wait(MORE)
        window.type("@")
        begun = time.monotonic()
        window.type(CTRL_C)
        window.wait("Interrupted.", 2)
        window.wait_until_idle()
        window.type(CTRL_U + "@" + CTRL_U + CTRL_D)
        assert window.leave() == 0
        assert time.monotonic() - begun < 2
    # The limit is 0.1 s, and a busy machine needs some room.
    assert slowest < 0.3


def test_menu_during_a_run_steers_with_the_path(server: FakeServer) -> None:
    create("notes.md")
    barrier = Barrier()
    server.reply(*anthropic_reply("Hel", barrier, "lo"))
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.send("Go")
        window.wait("Hel")
        window.type("@note")
        window.wait(lambda _: "notes.md" in window.text)
        window.type("\r")
        window.wait("\n> notes.md\n")
        window.type("\r")
        window.wait("Steering: notes.md")
        barrier.release()
        window.wait("Fine")
    assert asked(server) == ["Go", "notes.md"]


def test_escape_closes_the_menu(server: FakeServer) -> None:
    Path("main.py").touch()
    server.reply(*anthropic_reply("Fine"))
    with opened() as window:
        window.type("ask @main")
        window.wait("\n main.py")
        window.type("\x1b")
        window.wait(lambda text: "\n main.py" not in text, seconds=0.6)
        window.type("\r")
        window.wait("Fine")
        assert asked(server) == ["ask @main"]
        # What the arrows chose is taken back, and the menu opens again with an edit.
        window.wait_until_idle()
        window.type("/mod")
        window.wait("Use another model")
        window.type("\x1b[B")
        window.wait("> /model\n")
        window.type("\x1b")
        window.wait(lambda text: "Use another model" not in text and "> /mod\n" in text)
        window.type("e")
        window.wait("Use another model")


def test_alt_enter_with_an_open_menu_waits_for_the_end(server: FakeServer) -> None:
    Path("main.py").touch()
    barrier = Barrier()
    server.reply(*anthropic_reply(barrier, "First"))
    server.reply(*anthropic_reply("Second"))
    with opened() as window:
        window.send("Go")
        window.wait("Working")
        window.type("ask @main")
        window.wait("\n main.py")
        window.type("\x1b\r")
        window.wait("Follow-up: ask @main")
        barrier.release()
        window.wait("Second")
