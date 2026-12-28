"""The conversation in the terminal. It uses the SDK like any other application."""

import asyncio
import codecs
import json
import os
import re
import select
import signal
import sys
import termios
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Sequence
from contextlib import suppress
from importlib.metadata import version
from pathlib import Path
from typing import Literal, NamedTuple, TextIO, cast

from prompt_toolkit.application import Application
from prompt_toolkit.buffer import Buffer, CompletionState
from prompt_toolkit.completion import (
    CompleteEvent,
    Completer,
    Completion,
    ConditionalCompleter,
    DynamicCompleter,
)
from prompt_toolkit.data_structures import Size
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition, has_selection
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.history import DummyHistory
from prompt_toolkit.input.vt100 import Vt100Input
from prompt_toolkit.key_binding import (
    ConditionalKeyBindings,
    KeyBindings,
    KeyPress,
    KeyPressEvent,
    merge_key_bindings,
)
from prompt_toolkit.layout import (
    CompletionsMenu,
    ConditionalContainer,
    Dimension,
    FormattedTextControl,
    HSplit,
    Layout,
    VerticalAlign,
    Window,
)
from prompt_toolkit.output.vt100 import Vt100_Output
from prompt_toolkit.renderer import Renderer, print_formatted_text
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.widgets import TextArea
from wcwidth import grapheme_boundary_before, iter_graphemes

from ppi import (
    AgentEvent,
    AgentSession,
    CompactionError,
    HistoryItem,
    ImageContent,
    PpiError,
    TextContent,
    ThinkingLevel,
    UserInterface,
    UserMessage,
    list_sessions,
)
from ppi._commands import unknown
from ppi._files import FileSearch, Found, complete_path, quoted
from ppi.cli import as_typed, printable, session_title

ESCAPE_SECONDS = 0.1
"""After that it is the key, and not the start of what another key sends."""

DOUBLE_PRESS_SECONDS = 0.5
"""How soon a second Ctrl-C has to follow to leave, as in pi."""

STOP_SECONDS = 1.0
"""How long after the end of a run Ctrl-C still belongs to stopping it."""

RESIZE_SECONDS = 0.3
"""How long the window must keep its size. Tmux says up to 0.25 s late what it is."""

READING_SECONDS = 0.5
"""How long the user must not have typed before keys count as the answer to a question."""

PRINTED_SIZE = 1 << 20
"""How many characters that extensions printed can wait to be shown."""

OUTCOME_LINES = 5
"""How much of the output of a tool is shown. The model and the session get it all."""

DIFF_LINES = 40
"""How much of what an edit changed is shown before it says how many more there are."""

LEVELS: dict[ThinkingLevel, str] = {
    "off": "No reasoning",
    "minimal": "Very brief reasoning",
    "low": "Light reasoning",
    "medium": "Moderate reasoning",
    "high": "Deep reasoning",
    "xhigh": "Extra-high reasoning",
    "max": "Maximum reasoning",
}
"""What each thinking level means, as in pi."""

KEYS = {
    "Enter": "Send the message. During an answer, it steers the agent",
    "Alt-Enter": "During an answer, send the message once the agent is done",
    "Ctrl-J": "Start a new line",
    "@": "Search for a file to name. Enter or Tab takes the marked one",
    "Tab": "Complete a command or a path",
    "Escape": "Close the menu",
    "Up, Down": "Go through earlier messages",
    "Up": "In the first line, take back the messages that were not sent yet",
    "Ctrl-C": "Close a question, or stop all agents. Once more to not wait for their tools",
    "": "When it is idle: clear the message, which Up brings back, and twice in a row "
    "to leave",
    "Ctrl-D": "Leave, if the message is empty",
    "Ctrl-S": "Put the message aside, or bring back the last one that was put aside",
}


def _shorten(text: str, length: int) -> str:
    return text if len(text) <= length else text[: length - 1] + "…"


def _keys_for_characters() -> KeyBindings:
    """Move over and delete what the user sees as one character.

    That can be several code points, such as a letter with its accents or a family
    emoji. The library would take them apart.
    """
    keys = KeyBindings()
    is_plain = ~has_selection

    def before(buffer: Buffer) -> int:
        line = buffer.document.current_line_before_cursor
        return len(line) - grapheme_boundary_before(line, len(line)) if line else 1

    def after(buffer: Buffer) -> int:
        line = buffer.document.current_line_after_cursor
        return len(next(iter_graphemes(line), " "))

    @keys.add("left", filter=is_plain)
    def _(event: KeyPressEvent) -> None:
        event.current_buffer.cursor_left(before(event.current_buffer))

    @keys.add("right", filter=is_plain)
    def _(event: KeyPressEvent) -> None:
        event.current_buffer.cursor_right(after(event.current_buffer))

    @keys.add("backspace", filter=is_plain)
    def _(event: KeyPressEvent) -> None:
        event.current_buffer.delete_before_cursor(before(event.current_buffer))

    @keys.add("delete", filter=is_plain)
    def _(event: KeyPressEvent) -> None:
        event.current_buffer.delete(after(event.current_buffer))

    return keys


class _Screen(Vt100_Output):
    def flush(self) -> None:
        # The terminal has gone. The end of its input, or SIGHUP, ends us in order.
        with suppress(OSError):
            super().flush()


class _Keyboard(Vt100Input):
    def read_keys(self) -> list[KeyPress]:
        keys = super().read_keys()
        if not keys:
            try:
                termios.tcgetattr(self.fileno())
            except termios.error:
                # Linux reports the end of a terminal as an error, which the library
                # ignores, and would then be told of again and again.
                self.stdin_reader.closed = True
        return keys


class _Renderer(Renderer):
    """Erases all that it drew, also if the window has become narrower since.

    The terminal wraps the lines then. The library does not expect that, and would leave
    some of them behind.

    While the window changes, nothing is drawn or erased: some terminals tell the size
    late, and from a wrong one we would erase finished lines.

    shortcut: what we draw after the terminal changed and before it says so can still
    leave a copy of the unfinished line, or take finished lines away. Print the whole
    conversation again, as pi does, if that matters.
    """

    _app: Application[object] | None = None
    _window: Window | None = None
    _drawn_size: Size | None = None
    _size: Size | None = None
    _rests_at = 0.0

    def is_resizing(self) -> bool:
        app = self._app
        if not app or app.is_done:
            return False
        size = self.output.get_size()
        if size != self._size:
            self._size = size
            self._rests_at = time.monotonic() + RESIZE_SECONDS
            # A bit later, because the clock of the event loop is not exact.
            asyncio.get_running_loop().call_later(RESIZE_SECONDS + 0.02, app.invalidate)
        return time.monotonic() < self._rests_at

    def request_absolute_cursor_position(self) -> None:
        """We do not use it, and the library would insist that we have erased."""

    def render(
        self, app: Application[object], layout: Layout, is_done: bool = False
    ) -> None:
        if self.is_resizing():
            return
        size = self.output.get_size()
        if size != self._drawn_size:
            self.erase()
        super().render(app, layout, is_done)
        if not self._app:
            self._app, self._size = app, size
        self._drawn_size, self._window = size, layout.current_window

    def erase(self, leave_alternate_screen: bool = True) -> None:
        if self.is_resizing():
            return
        screen, columns = self.last_rendered_screen, self.output.get_size().columns
        # These two do not wrap, and we would erase the conversation.
        wraps = not {"XTERM_VERSION", "STY"} & os.environ.keys()
        if screen and self._window and self._drawn_size and wraps:
            cursor = screen.get_cursor_position(self._window)
            is_narrower = columns < self._drawn_size.columns
            wrapped = cursor.x // columns if is_narrower else 0
            for y in range(cursor.y):
                row = screen.data_buffer[y]
                end = max((x for x in row if row[x].char != " "), default=-1)
                used = 0
                for x in sorted(x for x in row if x <= end):
                    if used + row[x].width > columns:
                        wrapped += 1
                        used = 0
                    used += row[x].width
            self.output.cursor_up(wrapped)
        super().erase(leave_alternate_screen)


class Terminal:
    """The terminal, kept from the programs and extensions that run inside of `ppi`.

    What they print is shown above the prompt, and they get no input.
    """

    def __init__(self, screen: TextIO) -> None:
        def size() -> Size:
            try:
                columns, rows = os.get_terminal_size(screen.fileno())
            except OSError:
                columns, rows = 0, 0
            return Size(rows=rows or 24, columns=columns or 80)

        self.output = _Screen(
            screen, size, term=os.environ.get("TERM"), enable_cpr=False
        )
        # After `< /dev/tty`, macOS cannot tell when there is input under that name.
        by_name = os.ttyname(0) == "/dev/tty"
        keyboard = os.ttyname(screen.fileno()) if by_name else os.dup(0)
        self.input = _Keyboard(open(keyboard, encoding="utf-8"))  # noqa: SIM115
        self.app: Application[None] | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        """The event loop, once `app` runs in it."""
        self._modes = termios.tcgetattr(self.input.fileno())
        self._stderr = os.dup(2)
        self._closed = False
        self._waiting: StyleAndTextTuples = []
        """What `show` got while the window changed its size."""
        self._held: StyleAndTextTuples | None = None
        """What `show` got while a dialog is open, or None without one."""
        # shortcut: drops the oldest output if a program prints faster than the terminal
        # shows it. Write it to a file if that matters.
        self._printed: deque[str] = deque()
        # Each is written by one thread only, so that no lock can stop a signal handler.
        self._dropped = self._dropped_shown = 0
        self._kept = self._taken = 0
        """How many characters came into `_printed`, and were taken out to be shown."""
        self._read_end, write_end = os.pipe()
        self._stop_reading, self._stop = os.pipe()
        os.dup2(write_end, 1)
        os.dup2(write_end, 2)
        os.close(write_end)
        nothing = os.open(os.devnull, os.O_RDONLY)
        os.dup2(nothing, 0)
        os.close(nothing)
        # A thread, because an extension that prints a lot blocks the event loop until
        # somebody reads it.
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def show(self, text: str, style: str = "") -> None:
        """Print lines above the prompt, where they stay."""
        self.show_styled([(style, printable(text + "\n"))])

    def show_styled(self, lines: StyleAndTextTuples) -> None:
        """Lines above the prompt, each with its own style."""
        waiting = self._waiting if self._held is None else self._held
        for style, text, *_ in lines:
            waiting.append((style, printable(text)))
        self.show_waiting()

    def use(self, app: Application[None]) -> None:
        """Draw the app from now on, below all that is shown."""
        self.renderer = _Renderer(app.renderer.style, self.output)
        app.renderer = self.renderer
        app.before_render += lambda _: self.show_waiting()
        self.app, self.loop = app, asyncio.get_running_loop()

    def pause(self) -> None:
        """Show nothing until `resume`, so that a dialog stays where it is."""
        self._held = []

    def resume(self, outcome: str = "") -> None:
        """Show what became of the dialog, and then all that waits."""
        held, self._held = self._held or [], None
        if outcome:
            self.show(outcome)
        self._waiting += held
        self.show_waiting()
        self._show_printed()

    @property
    def is_behind(self) -> bool:
        """Whether something could not be shown yet, or keys have not been read yet."""
        keys, _, _ = select.select([self.input.fileno()], [], [], 0)
        return bool(self._waiting or keys)

    def show_waiting(self) -> None:
        app = self.app if self.app and self.app.is_running else None
        if not self._waiting or (app and self.renderer.is_resizing()):
            return
        waiting, self._waiting = self._waiting, []
        if app:
            app.renderer.erase()
        print_formatted_text(self.output, waiting, Style([]))
        if app:
            app.renderer.render(app, app.layout)

    def close(self) -> None:
        """Give the terminal back as it was. Safe to repeat."""
        if self._closed:
            return
        self._closed = True
        with suppress(termios.error):
            termios.tcsetattr(self.input.fileno(), termios.TCSANOW, self._modes)
        # An extension may have replaced or closed it.
        with suppress(Exception):
            sys.stderr.flush()
        os.dup2(self._stderr, 1)
        os.dup2(self._stderr, 2)
        os.dup2(self.input.fileno(), 0)
        self.loop = None
        os.close(self._stop)
        self._reader.join(1)
        if self.app and self.app.is_running:
            self.app.renderer.erase()
        self.app = None
        self.resume()

    def _read(self) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        rest = ""
        stopping = False
        while not stopping:
            ends = [self._read_end, self._stop_reading]
            # A question without a newline must not stay hidden.
            ready, _, _ = select.select(ends, [], [], 0.3 if rest else None)
            if not ready:
                self._keep(rest)
                rest = ""
            # Then one read gets all that is left, because a pipe holds no more.
            stopping = self._stop_reading in ready
            if self._read_end in ready:
                data = os.read(self._read_end, 1 << 16)
                stopping = stopping or not data
                *lines, rest = (rest + decoder.decode(data)).split("\n")
                if rest and (stopping or len(rest) > 1 << 16):
                    lines.append(rest)
                    rest = ""
                if lines:
                    self._keep("\n".join(lines))
        if rest:
            self._keep(rest)

    def _keep(self, text: str) -> None:
        with suppress(IndexError):
            while self._kept - self._taken + len(text) > PRINTED_SIZE:
                part = self._printed.popleft()
                self._kept -= len(part)
                self._dropped += part.count("\n") + 1
        self._kept += len(text)
        self._printed.append(text)
        if loop := self.loop:
            # It may have ended just now. Then close() shows the rest.
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(self._show_printed)
        elif not self._closed:
            self._show_printed()

    def _show_printed(self) -> None:
        if self._held is not None:
            # There, the oldest is dropped if it becomes too much.
            return
        try:
            if dropped := self._dropped - self._dropped_shown:
                self._dropped_shown += dropped
                self.show(f"({dropped} lines dropped)", "dim")
            parts = []
            with suppress(IndexError):
                for _ in range(len(self._printed)):
                    parts.append(self._printed.popleft())
                    self._taken += len(parts[-1])
            if parts:
                self.show("\n".join(parts), "dim")
        except Exception as error:
            if not self.loop:
                raise
            # The event loop would print it, we would fail to show that, and so on.
            if self.app and self.app.is_running and not self.app.is_done:
                self.app.exit(exception=error)


class Dialogs(UserInterface):
    """Shows what extensions tell and ask, also before the conversation begins.

    The question moves up above the prompt, so that all of it can be read however long it
    is. It is answered with a line of text. What the user was just typing goes on in the
    draft of the message, and only what comes after a short rest is the answer.
    """

    def __init__(self, terminal: Terminal) -> None:
        self.terminal = terminal
        self.status: dict[str, str] = {}
        self._answer: asyncio.Future[str | None] | None = None
        """For the open dialog, what the user types, or None without an answer."""
        self._turn = asyncio.Lock()
        """Held while one is open: an extension can ask while the user chooses a model."""
        self._dismissed = float("-inf")
        """When the user last closed one without an answer."""
        self._asked = self._waited = 0.0
        """When the open one began, and how long all earlier ones were open."""
        self.is_ready = False
        """Whether what the user types is the answer."""
        self._timer: asyncio.TimerHandle | None = None
        self._parse: Callable[[str], str | None] = str
        """The answer that a text means, or None if it means none."""
        self._label = self._hint = ""
        self.field = TextArea(
            prompt=lambda: self._label,
            multiline=False,
            accept_handler=self._accept,
            history=DummyHistory(),
        )
        self.draft = TextArea(
            prompt="> ",
            height=lambda: Dimension(
                min=1, max=max(1, terminal.output.get_size().rows // 2)
            ),
            dont_extend_height=True,
            # The conversation opens the menu itself, also after a deletion.
            complete_while_typing=False,
        )
        """The next message, which the user can already write before the conversation."""
        is_ready = Condition(lambda: self.is_ready)
        keys = KeyBindings()

        @keys.add("escape", eager=True, filter=is_ready)
        def _(_: object) -> None:
            self.dismiss()

        hint = Window(FormattedTextControl(lambda: [("dim", self._hint)]), height=1)
        self.container = HSplit(
            [
                ConditionalContainer(self.draft, ~is_ready),
                ConditionalContainer(self.field, is_ready),
                ConditionalContainer(hint, Condition(lambda: self.is_open)),
            ],
            key_bindings=keys,
        )

    @property
    def is_open(self) -> bool:
        return self._answer is not None

    @property
    def is_just_dismissed(self) -> bool:
        """Whether Ctrl-C can still be meant for the last one."""
        return time.monotonic() - self._dismissed < STOP_SECONDS

    def clock(self) -> float:
        """Seconds that stand still while a question waits for the user."""
        return (self._asked if self.is_open else time.monotonic()) - self._waited

    def notify(
        self, message: str, type: Literal["info", "warning", "error"] = "info"
    ) -> None:
        styles = {"info": "", "warning": "ansiyellow", "error": "ansired"}
        self.terminal.show(f"\n{message}", styles[type])

    def set_status(self, key: str, text: str | None) -> None:
        self.status.pop(key, None)
        if text is not None:
            self.status[key] = text
        if self.terminal.app:
            self.terminal.app.invalidate()

    async def select(self, title: str, options: Sequence[str]) -> str | None:
        lines = [f"{number:4}  {_flat(text)}" for number, text in enumerate(options, 1)]
        numbers = {str(number): text for number, text in enumerate(options, 1)}
        label = f"Number from 1 to {len(options)}: "
        return await self._ask("\n".join([title, *lines]), label, numbers.get)

    async def confirm(self, title: str, message: str = "") -> bool | None:
        def parse(text: str) -> str | None:
            answers = {"y": "yes", "yes": "yes", "n": "no", "no": "no"}
            return answers.get(text.lower())

        question = f"{title}\n{message}".rstrip()
        answer = await self._ask(question, "yes or no: ", parse)
        return None if answer is None else answer == "yes"

    async def input(self, title: str, placeholder: str = "") -> str | None:
        example = f" ({_flat(placeholder)})" if placeholder else ""
        return await self._ask(title + example, "> ", str)

    def dismiss(self) -> bool:
        """Close the open dialog without an answer. Returns whether there was one."""
        if not self._answer or self._answer.done():
            return False
        self._answer.set_result(None)
        self._dismissed = time.monotonic()
        return True

    async def wait_until_closed(self) -> None:
        while self._answer:
            await asyncio.wait([self._answer])

    async def _ask(
        self, question: str, label: str, parse: Callable[[str], str | None]
    ) -> str | None:
        async with self._turn:
            return await self._ask_now(question, label, parse)

    async def _ask_now(
        self, question: str, label: str, parse: Callable[[str], str | None]
    ) -> str | None:
        app = self.terminal.app
        self.terminal.show(f"\n{question}", "bold")
        self.terminal.pause()
        self._label, self._parse = label, parse
        self._hint = "What you type now is not the answer yet. Ctrl-C to give no answer"
        self.field.text = ""
        self._asked = time.monotonic()
        self._answer = asyncio.get_running_loop().create_future()
        answer = None
        self._wait_for_rest()
        try:
            if app:
                app.invalidate()
                answer = await self._answer
            else:
                answer = await self._run_alone(self._answer)
            return answer
        finally:
            # Somebody may wait for it.
            self._answer.cancel()
            self._answer = None
            self._waited += time.monotonic() - self._asked
            self.is_ready = False
            if self._timer:
                self._timer.cancel()
            if app:
                app.layout.focus(self.draft)
            self.terminal.resume(
                "(no answer)" if answer is None else f"> {_flat(answer)}"
            )

    async def _run_alone(self, answer: asyncio.Future[str | None]) -> str | None:
        """Be the whole interface, because the conversation has not begun."""
        keys = KeyBindings()

        @keys.add("c-c")
        def _(_: object) -> None:
            self.dismiss()

        @keys.add("enter", filter=Condition(lambda: not self.is_ready))
        def _(_: object) -> None:
            """Nothing can be sent yet."""

        app: Application[None] = Application(
            Layout(self.container, focused_element=self.draft),
            key_bindings=keys,
            input=self.terminal.input,
            output=self.terminal.output,
            erase_when_done=True,
        )
        self.use(app)
        answer.add_done_callback(lambda _: _leave(app))
        try:
            await app.run_async(handle_sigint=False, set_exception_handler=False)
        except EOFError:
            # The terminal has gone. The conversation will notice, too.
            pass
        finally:
            self.terminal.app = None
        return answer.result() if answer.done() else None

    def use(self, app: Application[None]) -> None:
        """Ask in this app from now on. It has to contain our `container`."""

        def note_key(_: object) -> None:
            if self.is_open and not self.is_ready:
                self._wait_for_rest()

        app.key_processor.before_key_press += note_key
        self.terminal.use(app)

    def _wait_for_rest(self) -> None:
        if self._timer:
            self._timer.cancel()
        loop = asyncio.get_running_loop()
        self._timer = loop.call_later(READING_SECONDS, self._get_ready)

    def _get_ready(self) -> None:
        app = self.terminal.app
        if self._is_hidden():
            self._hint = "Make the window larger to answer. Ctrl-C to give no answer"
        elif app and app.is_running and not self.terminal.is_behind:
            self.is_ready = True
            self._hint = "Enter to answer, Ctrl-C to give no answer"
            app.layout.focus(self.field)
        if not self.is_ready:
            self._wait_for_rest()
        if app:
            app.invalidate()

    def _is_hidden(self) -> bool:
        """Whether the window has no room for a line of the question above what we draw."""
        return self.terminal.output.get_size().rows <= 4 + bool(self.status)

    def _accept(self, buffer: Buffer) -> bool:
        if self._is_hidden():
            self._hint = "Make the window larger to answer. Ctrl-C to give no answer"
            return True
        text = " ".join(buffer.text.splitlines()).strip()
        answer = self._parse(text)
        if answer is None:
            self._hint = f"No answer yet: {self._label}(Ctrl-C to give none)"
        elif self._answer and not self._answer.done():
            self._answer.set_result(answer)
        # Whether to keep the text.
        return False


def _leave(app: Application[None]) -> None:
    if app.is_running and not app.is_done:
        app.exit()


class Command(NamedTuple):
    description: str
    run: Callable[[str], None]
    """Gets what follows the name."""
    options: Callable[[], dict[str, str]] | None = None
    """What can follow the name, each with its description."""


class _Options(Completer):
    """Offers texts with their descriptions, each for the end of the draft."""

    def __init__(self, options: dict[str, str], replaced: int) -> None:
        self._options = options
        self._replaced = replaced
        """How many characters at the end it replaces."""

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterable[Completion]:
        for text, description in self._options.items():
            yield Completion(
                text,
                -self._replaced,
                display=_flat(text),
                display_meta=_flat(description),
            )


class _Path(NamedTuple):
    """The word at the cursor, as the start of a path."""

    draft: Document
    """With the cursor at the end of the word, because all of the word is replaced."""
    start: int
    folder: str
    """The directory that was chosen before, or nothing."""
    typed: str
    is_search: bool


class _Files(NamedTuple):
    """The menu with files."""

    state: CompletionState
    path: _Path
    paths: list[str]


class Conversation:
    """Shows one session at a time, and sends it what the user types."""

    def __init__(
        self,
        dialogs: Dialogs,
        session: AgentSession,
        change: Callable[[Path | None], Awaitable[AgentSession]],
    ) -> None:
        """`change` leaves the session for the one in a file, or for a new one."""
        self.commands = {
            "/compact": Command(
                "Summarize the older part. What follows says what matters",
                self._compact,
            ),
            "/help": Command("Show the commands and keys", lambda _: self._help()),
            "/model": Command(
                "Use another model, as provider/id. Without one, choose from a list",
                self._choose_model,
                self._models,
            ),
            "/name": Command(
                "Name the session, to find it later. Without a name, show it",
                self._name,
            ),
            "/new": Command("Go on in a new session", lambda _: self._begin_new()),
            "/thinking": Command(
                "Set how much the model thinks, as /thinking high. Without a level, "
                "choose from a list",
                self._choose_level,
                self._levels,
            ),
            "/quit": Command("Leave", lambda _: self._quit()),
            "/reload": Command(
                "Load settings, extensions, skills, templates and instructions again",
                lambda _: self._start(self._reload()),
            ),
            "/resume": Command(
                "Choose another session of this directory to go on in",
                lambda _: self._choose_session(),
            ),
            "/session": Command(
                "Show the file, ID, name, messages, tokens and cost of the session",
                lambda _: self._describe_session(),
            ),
            "/stash": Command(
                "Bring back a message that Ctrl-S put aside. Lists them, the newest first",
                lambda _: self._choose_stashed(),
            ),
        }
        self._dialogs = dialogs
        self._terminal = terminal = dialogs.terminal
        self._session = session
        self._change = change
        self._unsubscribe: Callable[[], None] = lambda: None
        self._is_leaving = False
        """Whether the next session is being started."""
        self._is_cut_short = False
        """Whether Ctrl-C came before the last session had ended."""
        self._prompting: asyncio.Task[None] | None = None
        """Runs the agent for a message of the user."""
        self._waiting: asyncio.Task[None] | None = None
        """Waits for the end of a run that an extension started."""
        self._aborting: asyncio.Task[None] | None = None
        self._running_commands: set[asyncio.Task[None]] = set()
        """Those of extensions."""
        self._is_stopping = False
        self._stopped = float("-inf")
        """When a run last ended, or Ctrl-C was pressed soon after that."""
        self._cleared = float("-inf")
        """When Ctrl-C was last pressed while nothing ran."""
        self._line = ""
        """The line of the answer that is still being written."""
        self._block: int | None = None
        """The part of the answer it belongs to, or None before the first one."""
        self._tools: dict[str, str] = {}
        """What each tool that runs now does, by the ID of the call."""
        self._progress: dict[str, str] = {}
        self._is_compacting = False
        self._started: float | None = None
        """When the run began, by the clock of the dialogs, or None without one."""
        self._ticking: asyncio.TimerHandle | None = None
        self._tokens = self._cost = ""
        """Empty before the first answer."""
        self._stashed: list[tuple[str, int]] = []
        """The messages put aside with Ctrl-S, with where the cursor was. The newest is
        last. They belong to this `ppi`, and go neither into a session nor to the model."""

        self._editor = dialogs.draft
        self._editor.completer = ConditionalCompleter(
            DynamicCompleter(self._completer),
            Condition(lambda: self._is_edited and self._editor.text.startswith("/")),
        )
        self._editor.buffer.on_completions_changed += _replace_all
        self._is_edited = False
        """Whether the user wrote the draft as it is. One from the history or that was
        given back gets no menu, which would take the next Up or Down."""
        self._before_key = self._draft()
        self._completing: asyncio.Task[None] | None = None
        """Asks an extension what can follow its command."""
        self._search: FileSearch | None = None
        self._files: _Files | None = None
        self._menu_note = ""
        """Is shown below the menu."""
        self._folder: _Path | None = None
        """The last directory that was chosen, in which the search goes on."""
        activity = Window(
            FormattedTextControl(self._activity),
            wrap_lines=True,
            dont_extend_height=True,
        )
        statuses = Window(FormattedTextControl(self._statuses), height=1)
        is_asked = Condition(lambda: dialogs.is_open)
        interrupt = KeyBindings()

        @interrupt.add("c-c")
        def _(_: object) -> None:
            self._interrupt()

        self._app: Application[None] = Application(
            Layout(
                HSplit(
                    [
                        ConditionalContainer(
                            activity,
                            ~is_asked & Condition(lambda: bool(self._activity())),
                        ),
                        Window(height=1),
                        dialogs.container,
                        CompletionsMenu(max_height=12),
                        ConditionalContainer(
                            Window(
                                FormattedTextControl(
                                    lambda: [("dim", f" {self._menu_note}")]
                                ),
                                height=1,
                            ),
                            Condition(lambda: bool(self._menu_note)),
                        ),
                        ConditionalContainer(
                            statuses, Condition(lambda: bool(dialogs.status))
                        ),
                        Window(FormattedTextControl(self._status), height=1),
                    ],
                    align=VerticalAlign.TOP,
                ),
                focused_element=self._editor,
            ),
            key_bindings=merge_key_bindings(
                [
                    interrupt,
                    _keys_for_characters(),
                    ConditionalKeyBindings(
                        self._keys(), Condition(lambda: not dialogs.is_ready)
                    ),
                ]
            ),
            input=terminal.input,
            output=terminal.output,
            erase_when_done=True,
        )
        self._app.ttimeoutlen = ESCAPE_SECONDS
        self._app.key_processor.before_key_press += self._note_draft
        self._app.key_processor.after_key_press += self._update_menu

    async def run(self) -> int:
        """Talk until the user leaves, and return the exit status."""
        loop = asyncio.get_running_loop()
        if signal.getsignal(signal.SIGINT) != signal.SIG_IGN:
            # The key does not send it while we read the keyboard, but others may.
            loop.add_signal_handler(signal.SIGINT, self._interrupt)
        self._unsubscribe = self._session.subscribe(self._listen)
        # Extensions may have asked something without waiting for the answer.
        await self._dialogs.wait_until_closed()
        self._terminal.show(f"ppi {version('ppi-agent')}. /help lists the commands.")
        self._warn_about_commands()
        self._show_earlier_messages()
        self._dialogs.use(self._app)
        if not self._session.is_idle:
            self._wait_for_extension()
        try:
            await self._app.run_async(handle_sigint=False, set_exception_handler=False)
        except EOFError:
            # The terminal has gone.
            return 128 + signal.SIGHUP
        finally:
            while tasks := self._running_commands | (
                {self._prompting} if self._prompting else set()
            ):
                for task in tasks:
                    task.cancel()
                # A second signal, which cancels us, does not wait for the tools.
                with suppress(asyncio.CancelledError):
                    await asyncio.wait(tasks)
        return 0

    def _warn_about_commands(self) -> None:
        for command in self._session.commands:
            if f"/{command.name}" in self.commands:
                owner = (
                    f"in {command.resource.path}"
                    if command.resource
                    else f'of the extension "{command.extension}"'
                )
                self._terminal.show(
                    f"The command /{command.name} {owner} "
                    "cannot be used here, because ppi has one with that name.",
                    "ansiyellow",
                )

    async def _reload(self) -> None:
        try:
            await self._session.reload()
        except asyncio.CancelledError:
            self._show_error(
                "The reload was stopped, so there may be no extensions now. Use /reload "
                "again before you go on."
            )
            raise
        names = "\n".join(f"  {name}" for name in self._session.extensions)
        self._terminal.show(
            f"\nLoaded the settings again, and these extensions:\n{names or '  (none)'}",
            "dim",
        )
        if texts := [
            f"  /{info.name}" for info in self._session.commands if info.resource
        ]:
            names = "\n".join(texts)
            self._terminal.show(
                f"And these skills and prompt templates:\n{names}", "dim"
            )
        for warning in self._session.warnings:
            self._terminal.show(f"Warning: {warning}", "ansiyellow")
        self._warn_about_commands()

    def _keys(self) -> KeyBindings:
        keys = KeyBindings()
        buffer = self._editor.buffer

        @keys.add("enter")
        def _(_: object) -> None:
            files = self._open_files()
            if files and files.state.complete_index is not None:
                self._choose_file(files, files.state.complete_index)
            else:
                self._submit("steer")

        @keys.add("escape", "enter")
        def _(_: object) -> None:
            self._submit("followUp")

        @keys.add("escape", filter=Condition(lambda: bool(buffer.complete_state)))
        def _(_: object) -> None:
            buffer.cancel_completion()
            self._menu_note = ""
            # The draft may be as it was before the choice, which is no edit.
            self._note_draft(None)

        @keys.add("tab")
        def _(_: object) -> None:
            if files := self._open_files():
                self._choose_file(files, files.state.complete_index or 0)
            elif buffer.complete_state:
                buffer.complete_next()
            elif (
                buffer.text.strip()
                and (name := self._command(buffer.text))
                and name.startswith(buffer.text)
            ):
                # The menu is not there yet.
                buffer.text = name
                buffer.cursor_position = len(name)
            elif buffer.text.startswith("/") and (
                found := list(
                    self._completer().get_completions(
                        buffer.document, CompleteEvent(completion_requested=True)
                    )
                )
            ):
                # Not by `start_completion`, which would come after an Enter that is
                # already there.
                buffer.complete_state = CompletionState(Document(buffer.text), found)
                buffer.go_to_completion(0)
            elif self._names_other_command():
                self._look_up_arguments(is_asked=True)
            elif path := self._path():
                self._look_up(path, is_asked=True)

        @keys.add("c-j")
        def _(_: object) -> None:
            buffer.insert_text("\n")

        @keys.add("c-s")
        def _(_: object) -> None:
            self._stash_or_take()

        @keys.add(
            "up",
            filter=Condition(
                lambda: (
                    self._has_queued()
                    and buffer.document.on_first_line
                    and not (buffer.complete_state or self._dialogs.is_open)
                )
            ),
        )
        def _(_: object) -> None:
            self._give_back()

        @keys.add(
            "c-d",
            filter=Condition(lambda: not (buffer.text or self._dialogs.is_open)),
        )
        def _(_: object) -> None:
            self._quit()

        return keys

    def _stash_or_take(self) -> None:
        """Ctrl-S: put the draft aside, or bring back the one put aside last.

        With a question open, what is typed is not the draft, so nothing is stashed.
        """
        if self._dialogs.is_open or self._is_leaving:
            return
        buffer = self._editor.buffer
        if text := buffer.text:
            self._stashed.append((text, buffer.cursor_position))
            buffer.reset()
        elif self._stashed:
            text, cursor = self._stashed.pop()
            buffer.text = text
            buffer.cursor_position = cursor
            # Like one that Up brings back: not edited, so it opens no menu.
            self._is_edited = False
            self._note_draft(None)
        self._app.invalidate()

    def _command(self, text: str) -> str | None:
        """The command that it names. As in pi, the start of the name is enough.

        Not if more follows, because that can also be a message about a path.
        """
        names = self._descriptions()
        first = text.partition(" ")[0]
        if first in names:
            return first
        return next((name for name in names if name.startswith(text)), None)

    def _descriptions(self) -> dict[str, str]:
        """All commands. As in pi, our own ones win over all others."""
        ours = {name: command.description for name, command in self.commands.items()}
        found = {
            # That of a skill can be a whole paragraph.
            f"/{info.name}": _shorten(_flat(info.description), 100)
            if info.resource
            else info.description
            for info in self._session.commands
        }
        return ours | {name: found[name] for name in found if name not in ours}

    def _completer(self) -> Completer:
        """For the name of a command, or for what follows it."""
        text = self._editor.text
        name, space, typed = text.partition(" ")
        command = self.commands.get(name)
        if space and command and command.options:
            parts = typed.casefold().split()
            options = {
                option: description
                for option, description in command.options().items()
                if all(part in option.casefold() for part in parts)
            }
            return _Options(options, len(typed))
        commands = self._descriptions()
        return _Options(
            {name: commands[name] for name in commands if name.startswith(text)},
            len(text),
        )

    def _draft(self) -> tuple[str, int]:
        """The text, and which one of the history it is."""
        return self._editor.text, self._editor.buffer.working_index

    def _note_draft(self, _: object) -> None:
        # How long an Escape waits for the rest of Alt-Enter, which comes with it.
        is_open = self._editor.buffer.complete_state
        self._app.timeoutlen = ESCAPE_SECONDS if is_open else 1
        self._before_key = self._draft()

    def _update_menu(self, _: object) -> None:
        """Offer again what fits, after a key that changed the draft in any way."""
        (before, was_at), (text, is_at) = self._before_key, self._draft()
        buffer = self._editor.buffer
        if not buffer.complete_state:
            self._menu_note = ""
        # Choosing in the menu changes the draft too, but leaves the menu open.
        if (before, was_at) == (text, is_at) or buffer.complete_state:
            return
        self._is_edited = was_at == is_at
        if self._completing:
            self._completing.cancel()
        path = self._path()
        if path and path.is_search:
            # What was pasted opens no menu, because Enter would choose from it.
            if self._is_edited and len(text) - len(before) < 2:
                self._look_up(path)
            return
        if self._search:
            self._search.stop()
            self._search = None
        if self._is_edited and self._names_other_command():
            self._look_up_arguments()
        elif self._is_edited and text:
            buffer.start_completion()

    def _names_other_command(self) -> bool:
        """Whether the draft has a name that is not one of ours, and what follows it."""
        name, space, _ = self._editor.text.partition(" ")
        return bool(space) and name.startswith("/") and name not in self.commands

    def _look_up_arguments(self, is_asked: bool = False) -> None:
        """Offer what the extension of the command says, once it does.

        If the user has asked with Tab, take the first, or else complete a path.
        """
        text = self._editor.text
        name, _, typed = text.partition(" ")

        async def offer() -> None:
            found = await self._session.complete_command(name[1:], typed)
            draft = Document(text)
            options = _Options(found, len(typed))
            state = self._open_menu(
                draft, [*options.get_completions(draft, CompleteEvent())]
            )
            if is_asked and state:
                self._editor.buffer.go_to_completion(0)
            elif is_asked and self._editor.text == text and (path := self._path()):
                self._look_up(path, is_asked=True)

        if self._completing:
            self._completing.cancel()
        self._completing = self._app.create_background_task(offer())

    def _path(self) -> _Path | None:
        """What the user types of a path, if the cursor is in or after a word."""
        document = self._editor.buffer.document
        before = document.current_line_before_cursor
        after = document.current_line_after_cursor
        if not before or before[-1].isspace():
            return None
        rest = "" if not after or after[0].isspace() else after.split(None, 1)[0]
        end = document.cursor_position + len(rest)
        draft = Document(document.text, end)
        if (folder := self._folder) and draft.text.startswith(folder.draft.text):
            typed = draft.text[len(folder.draft.text) : end]
            if end >= len(folder.draft.text) and not any(map(str.isspace, typed)):
                return folder._replace(draft=draft, typed=typed)
        self._folder = None
        quote = before.rfind('"')
        is_open = before.count('"') % 2 and f" {before}"[quote].isspace()
        word = before[quote:] if is_open else before.split()[-1]
        word += rest
        is_search = word.startswith("@")
        return _Path(
            draft, end - len(word), "", word[is_search or bool(is_open) :], is_search
        )

    def _look_up(self, path: _Path, is_asked: bool = False) -> None:
        """Offer the files that fit once they are found.

        If the user has asked with Tab, take the best one that a search finds, and the
        only one that completes a path.
        """

        async def offer() -> None:
            draft = path.draft
            if self._editor.text != draft.text:
                return
            paths, note = await self._find(path)
            options = [
                Completion(
                    quoted(found),
                    path.start - draft.cursor_position,
                    display=self._cut(_flat(found)),
                )
                for found in paths
            ]
            if is_asked and self._open_files():
                self._editor.buffer.complete_state = None
            if not (state := self._open_menu(draft, options, note)):
                return
            self._files = files = _Files(state, path, paths)
            if is_asked and (path.is_search or len(paths) == 1):
                self._choose_file(files, 0)
            elif is_asked or any(map(str.isalnum, path.typed)):
                # Marks it. The draft stays as it is until the user takes it.
                state.go_to_index(0)

        self._app.create_background_task(offer())

    async def _find(self, path: _Path) -> Found:
        # Where the session is, and its tools too.
        directory = "."
        if not path.is_search:
            typed = path.folder + path.typed
            return await asyncio.to_thread(complete_path, directory, typed)
        if not self._search or self._search.folder != path.folder:
            if self._search:
                self._search.stop()
            self._search = FileSearch(directory, path.folder)
        return await self._search.find(path.typed)

    def _open_menu(
        self, draft: Document, options: list[Completion], note: str = ""
    ) -> CompletionState | None:
        """Offer what was found late, unless the draft or the menu is another one now."""
        buffer = self._editor.buffer
        if buffer.text != draft.text or buffer.complete_state:
            return None
        self._menu_note = note
        self._app.invalidate()
        if options:
            buffer.complete_state = CompletionState(draft, options)
        return buffer.complete_state

    def _open_files(self) -> _Files | None:
        state = self._editor.buffer.complete_state
        return self._files if self._files and self._files.state is state else None

    def _choose_file(self, files: _Files, index: int) -> None:
        buffer = self._editor.buffer
        buffer.go_to_completion(index)
        buffer.complete_state = None
        self._menu_note = ""
        folder = files.paths[index]
        if folder.endswith("/"):
            draft = Document(buffer.text[: buffer.cursor_position])
            self._folder = files.path._replace(draft=draft, folder=folder, typed="")
            if files.path.is_search and (path := self._path()):
                self._look_up(path)

    def _cut(self, path: str) -> str:
        """The end of the path, which tells more than its start, as far as it fits."""
        room = self._terminal.output.get_size().columns - 4
        if get_cwidth(path) <= room:
            return path
        start = len(path)
        while (room := room - get_cwidth(path[start - 1])) > 0:
            start -= 1
        return f"…{path[start:]}"

    def _submit(self, behavior: Literal["steer", "followUp"]) -> None:
        buffer = self._editor.buffer
        text = buffer.text.strip()
        if not text or self._dialogs.is_open or self._is_leaving:
            # What was meant to be sent when a question came up stays in the draft. So
            # does what is for the next session.
            return
        # Of the text as it was typed, so that a space in front makes it a message.
        # The start of a name is enough, as `_command` decides below.
        if not self._command(text) and (
            why := unknown(buffer.text, self._descriptions(), self._builtin())
        ):
            # Not a command, and not sent either: it stays to be corrected.
            self._show_error(why)
            return
        buffer.append_to_history()
        buffer.reset()
        if name := self._command(text):
            rest = text.partition(name)[2]
            if name in self.commands:
                self.commands[name].run(rest.strip())
                return
            text = name + rest
        is_command = text.partition(" ")[0] in {
            f"/{command.name}"
            for command in self._session.commands
            if not command.resource
        }
        self._start(self._session.prompt(text, streaming_behavior=behavior), is_command)

    def _builtin(self) -> list[str]:
        """The built-in extensions that are on, as `builtin:name`."""
        return [
            name for name in self._session.extensions if name.startswith("builtin:")
        ]

    def _start(
        self, work: Coroutine[None, None, object], is_command: bool = False
    ) -> None:
        # At once, because Ctrl-C can come before the event loop would start it.
        loop = asyncio.get_running_loop()
        task = asyncio.Task(self._finish(work), loop=loop, eager_start=True)
        if not task.done():
            if is_command:
                self._running_commands.add(task)
                task.add_done_callback(self._end_command)
            else:
                self._prompting = task
                self._start_clock()
                task.add_done_callback(self._settle)
        self._app.invalidate()

    async def _finish(self, work: Coroutine[None, None, object]) -> None:
        try:
            await work
        except (asyncio.CancelledError, CompactionError):
            # An event has told of it.
            pass
        except Exception as error:  # noqa: BLE001, the conversation goes on
            self._finish_line()
            kind = "" if isinstance(error, PpiError) else f"{type(error).__name__}: "
            self._show_error(f"{kind}{error}")

    def _settle(self, task: asyncio.Task[None]) -> None:
        if task is self._prompting:
            self._prompting = None
            self._end_run()

    def _end_command(self, task: asyncio.Task[None]) -> None:
        self._running_commands.discard(task)
        self._stopped = time.monotonic()
        self._app.invalidate()

    def _wait_for_extension(self) -> None:
        """See to the end of a run that an extension started."""

        async def wait() -> None:
            await self._session.wait_for_idle()
            self._waiting = None
            self._end_run()

        if not self._prompting and not self._waiting:
            self._waiting = asyncio.create_task(wait())
            self._start_clock()

    def _start_clock(self) -> None:
        self._started = self._dialogs.clock()
        if self._ticking:
            self._ticking.cancel()
        self._tick()

    def _tick(self) -> None:
        """Show each new second, also while nothing arrives."""
        if self._started is not None:
            rest = 1 - (self._dialogs.clock() - self._started) % 1
            loop = asyncio.get_running_loop()
            # A bit later, because the clock of the event loop is not exact.
            self._ticking = loop.call_later(rest + 0.02, self._tick)
            self._app.invalidate()

    def _end_run(self) -> None:
        self._is_stopping = False
        self._is_compacting = False
        if not self._session.is_idle:
            # An extension, or the user, has already started another one.
            self._wait_for_extension()
            return
        self._started = None
        self._finish_line()
        self._tools.clear()
        self._progress.clear()
        self._stopped = time.monotonic()
        self._give_back()
        self._app.invalidate()

    def _has_queued(self) -> bool:
        """Whether there is anything to give back."""
        return any(
            item.extension is None
            for queue in self._session.get_queue()
            for item in queue
        )

    def _give_back(self) -> None:
        """As in pi, the user decides again about what has not been sent."""
        waiting = self._session.clear_queue()
        if texts := waiting["steering"] + waiting["followUp"]:
            texts += [self._editor.text] if self._editor.text.strip() else []
            self._editor.text = "\n\n".join(texts)
            self._editor.buffer.cursor_position = len(self._editor.text)
            self._is_edited = False
            # Ctrl-C or Up does this, and is no edit.
            self._note_draft(None)

    def _interrupt(self) -> None:
        now = time.monotonic()
        is_again = self._dialogs.is_just_dismissed
        if self._dialogs.dismiss() and not is_again:
            return
        for command in self._running_commands:
            _cancel(command)
        if self._prompting or not self._session.is_idle:
            self._is_stopping = True
            self._is_cut_short = not self._session.is_closed
            self._give_back()
            if not self._prompting:
                self._wait_for_extension()
                self._aborting = asyncio.create_task(self._session.abort())
            else:
                _cancel(self._prompting)
            self._app.invalidate()
        elif self._session.has_running_children:
            # Of sub-agents in the background. One press too many must not leave.
            self._stopped = now
            self._aborting = asyncio.create_task(self._session.abort())
        elif self._running_commands:
            self._app.invalidate()
        elif self._dialogs.is_just_dismissed or now - self._stopped < STOP_SECONDS:
            # One press too many must not leave.
            self._stopped = now
        elif now - self._cleared < DOUBLE_PRESS_SECONDS:
            self._quit()
        else:
            self._cleared = now
            # As in oh my pi: Up brings the draft back. It is not sent and not saved.
            self._editor.buffer.reset(append_to_history=True)

    def _quit(self) -> None:
        _leave(self._app)

    def _compact(self, instructions: str) -> None:
        self._start(self._session.compact(instructions or None))

    def _choose_model(self, name: str) -> None:
        if not name:
            self._start(self._ask_for_model(), is_command=True)
            return
        level = self._session.thinking_level
        if len(name.split()) > 1 and name not in self._models():
            self._show_error("Give only one model, as /model provider/id.")
            return
        try:
            self._session.set_model(name)
        except PpiError as error:
            self._show_error(str(error))
            return
        model = self._session.model
        text = f"\nModel: {model.provider}/{model.id}"
        if self._session.thinking_level != level:
            text += f", thinking level: {self._session.thinking_level}"
        self._terminal.show(text)

    async def _ask_for_model(self) -> None:
        models = self._models()
        present = f"{self._session.model.provider}/{self._session.model.id}"
        # Last, right above the question, where a long list leaves it in view.
        models[present] = models.pop(present)
        names = {f"{name}  {facts}".rstrip(): name for name, facts in models.items()}
        title = "Which model? Prices are per million tokens"
        if choice := await self._dialogs.select(title, list(names)):
            self._choose_model(names[choice])

    def _models(self) -> dict[str, str]:
        """What is known about each model. Those that could be used now come first."""
        present = self._session.model
        found: dict[str, str] = {}
        without_key: dict[str, str] = {}
        # The present one can be in no list.
        for model in [*self._session.known_models, present]:
            key = model.key_variable
            has_key = not key or bool(os.environ.get(key, "").strip())
            is_present = (model.provider, model.id) == (present.provider, present.id)
            facts = ["current"] if is_present else []
            if not has_key:
                facts.append("no API key")
            if model.context_window:
                facts.append(f"{model.context_window:,} tokens")
            if cost := model.cost:
                facts.append(f"${cost['input']:g} in, ${cost['output']:g} out")
            name = f"{model.provider}/{model.id}"
            (found if has_key else without_key)[name] = " · ".join(facts)
        return found | without_key

    def _name(self, name: str) -> None:
        if name:
            try:
                self._session.set_name(name)
            except PpiError as error:
                self._show_error(str(error))
                return
        name = self._session.name or "(none). To give it one, use /name NAME"
        self._terminal.show(f"\nName: {name}")

    def _describe_session(self) -> None:
        session = self._session
        file = session.session_file
        count = sum(message["role"] != "system" for message in session.messages)
        where = str(file) if file else "(none, because ppi runs with --no-session)"
        if file and not file.exists():
            where += " (not there before your first message)"
        self._terminal.show(
            f"\nFile: {where}\n"
            f"ID: {session.header['id']}\n"
            f"Name: {session.name or '(none)'}\n"
            f"Messages: {count:,}\n"
            f"Tokens: {session.usage['totalTokens']:,}\n"
            f"Cost: {self._price()}"
        )

    def _can_leave(self) -> bool:
        """Whether nothing runs that the user should stop first."""
        what = ""
        if self._prompting or not self._session.is_idle:
            what = "The agent is still working"
        elif self._running_commands - {asyncio.current_task()}:
            what = "A command is still running"
        if what:
            self._show_error(f"{what}. Stop it first with Ctrl-C, or wait for its end.")
        return not what

    def _begin_new(self) -> None:
        if self._can_leave():
            self._start(self._go_to(None))

    def _choose_session(self) -> None:
        if not self._session.session_file:
            self._show_error(
                "With --no-session nothing is saved, so no session can go on here. Use "
                "ppi --resume."
            )
        elif self._can_leave():
            self._start(self._ask_for_session(), is_command=True)

    async def _ask_for_session(self) -> None:
        cwd, present = str(self._session.header["cwd"]), self._session.session_file
        found = await asyncio.to_thread(lambda: list(list_sessions(cwd)))
        # The latest one last, where the user is looking.
        titles = {
            session_title(info): info.path
            for info in reversed(found)
            if not present or info.path.resolve() != present.resolve()
        }
        if not titles:
            self._show_error("This directory has no other session yet.")
            return
        choice = await self._dialogs.select("Which session?", list(titles))
        if choice and self._can_leave():
            self._start(self._go_to(titles[choice]))

    async def _go_to(self, file: Path | None) -> None:
        """Leave the session for the one in the file, or for a new one."""
        self._is_leaving = True
        try:
            session = await self._replace_session(file)
        except BaseException as error:
            if not self._app.is_running or self._app.is_done:
                raise
            if self._session.is_closed:
                # There is none to go on in.
                if isinstance(error, asyncio.CancelledError):
                    error = PpiError(
                        "You stopped the start of the next session, and the last one "
                        "has ended. If it was saved, ppi --resume goes on in it."
                    )
                self._app.exit(exception=error)
                return
            if isinstance(error, asyncio.CancelledError):
                self._show_error("Stopped, so this session goes on.")
            raise
        finally:
            self._is_leaving = False
        self._unsubscribe()
        self._session = session
        self._unsubscribe = session.subscribe(self._listen)
        self._tokens = self._cost = ""
        self._terminal.show(f"\n{'Resumed a' if file else 'New'} session.", "dim")
        self._warn_about_commands()
        self._show_earlier_messages()

    async def _replace_session(self, file: Path | None) -> AgentSession:
        try:
            return await self._change(file)
        except asyncio.CancelledError:
            is_ended = self._session.is_closed and self._is_cut_short
            if not is_ended or not self._app.is_running or self._app.is_done:
                raise
            # The user has only waited too long for the end of the last one.
            self._is_stopping = False
            return await self._change(file)

    def _levels(self) -> dict[str, str]:
        """The thinking levels that the present model takes, each with what it means."""
        return {level: LEVELS[level] for level in self._session.thinking_levels}

    def _choose_level(self, text: str) -> None:
        if not text:
            self._start(self._ask_for_level(), is_command=True)
            return
        level = next((one for one in LEVELS if one == text.casefold()), None)
        if level is None:
            self._show_error(
                f'Unknown thinking level "{text}". Available levels: '
                f"{', '.join(self._session.thinking_levels)}."
            )
            return
        self._set_level(level)

    def _set_level(self, wanted: ThinkingLevel) -> None:
        """Choose it, and say which one the model gets, as `/preset` does."""
        try:
            self._session.set_thinking_level(wanted)
        except PpiError as error:
            self._show_error(str(error))
            return
        got = self._session.thinking_level
        text = f"\nThinking level: {got}"
        if got != wanted:
            text += f". The model does not have the level {wanted}."
        self._terminal.show(text)

    async def _ask_for_level(self) -> None:
        levels = self._session.thinking_levels
        present = self._session.thinking_level
        # Last, right above the question, where it can be seen.
        order = [level for level in levels if level != present]
        if present in levels:
            order.append(present)
        if levels == ("off",):
            model = self._session.model
            self._terminal.show(
                f"\n{model.provider}/{model.id} does not support thinking.", "dim"
            )
        choices = [
            f"{level}  {LEVELS[level]}{' · current' if level == present else ''}"
            for level in order
        ]
        title = "How much should the model think?"
        if (answer := await self._dialogs.select(title, choices)) is not None:
            self._set_level(order[choices.index(answer)])

    def _choose_stashed(self) -> None:
        """`/stash`: the messages put aside, the newest first, as `/resume` lists sessions."""
        if not self._stashed:
            self._terminal.show(
                "\nNo message is put aside. Ctrl-S puts the one you are writing aside."
            )
            return
        self._start(self._ask_for_stashed(), is_command=True)

    async def _ask_for_stashed(self) -> None:
        """Bring back the one chosen from the list, with its cursor where it was."""
        places: dict[str, int] = {}
        for place in reversed(range(len(self._stashed))):
            line = _flat(self._stashed[place][0]).strip() or "(only spaces)"
            if len(line) > 80:
                # Also the end, because long ones often begin alike.
                line = f"{line[:50]} … {line[-25:]}"
            while line in places:
                line += " (another)"
            places[line] = place
        title = "Which message that was put aside?"
        choice = await self._dialogs.select(title, list(places))
        if choice is None:
            return
        text, cursor = self._stashed.pop(places[choice])
        buffer = self._editor.buffer
        # What is being written now is not lost: it goes onto the stash in its place.
        if current := buffer.text:
            self._stashed.append((current, buffer.cursor_position))
        buffer.text = text
        buffer.cursor_position = cursor
        # As one that Up brings back: not edited, so it opens no menu and is not sent.
        self._is_edited = False
        self._note_draft(None)
        self._app.invalidate()

    def _help(self) -> None:
        commands = self._descriptions()
        width = max(map(len, (commands | KEYS))) + 1
        lines = [f"{name:<{width}}{text}" for name, text in (commands | KEYS).items()]
        self._terminal.show("\n" + "\n".join(lines))

    def _listen(self, event: AgentEvent) -> None:
        if event["type"] == "message_update":
            update = event["assistantMessageEvent"]
            self._write(update["contentIndex"], update["delta"])
        elif event["type"] == "message_end":
            message = event["message"]
            if message["role"] == "user":
                self._show_user_message(message, self._session.history[-1].extension)
            elif message["role"] == "custom" and message["display"]:
                text = _text_in(message["content"])
                self._terminal.show(f"\n[{message['customType']}]\n{text}")
            elif message["role"] == "assistant":
                self._finish_line()
                self._block = None
                self._count()
                if message["stopReason"] == "aborted":
                    self._show_error("Interrupted.")
                elif message["stopReason"] == "error":
                    self._show_error(message.get("errorMessage", "The request failed."))
                elif message["stopReason"] == "length":
                    self._show_error(
                        "The answer was truncated: the model reached its output limit. "
                        "Ask for a shorter one."
                    )
        elif event["type"] == "auto_retry_start":
            # The failed answer has just said why.
            self._terminal.show(
                f"Retrying in {event['delayMs'] / 1000:g} s ({event['attempt']} of "
                f"{event['maxAttempts']})",
                "ansired",
            )
        elif event["type"] == "compaction_start":
            self._is_compacting = True
            self._wait_for_extension()
        elif event["type"] == "compaction_end":
            self._is_compacting = False
            self._count()
            if result := event.get("result"):
                after = result.get("estimatedTokensAfter", 0)
                again = ". Sending the request again" if event["willRetry"] else ""
                self._terminal.show(
                    f"\nSummarized the older part of the conversation: about "
                    f"{result['tokensBefore']:,} → {after:,} tokens{again}.",
                    "dim",
                )
            else:
                self._show_error(
                    event.get("errorMessage", "The compaction was cancelled.")
                )
        elif event["type"] == "agent_start":
            self._wait_for_extension()
        elif event["type"] == "tool_execution_start":
            what = _describe_call(event["toolName"], event["args"])
            self._tools[event["toolCallId"]] = what
        elif event["type"] == "tool_execution_update":
            # An extension can have changed the input.
            what = _describe_call(event["toolName"], event["args"])
            self._tools[event["toolCallId"]] = what
            text = _text_in(event["partialResult"]["content"], "\n")
            self._progress[event["toolCallId"]] = text.strip().split("\n")[-1]
        elif event["type"] == "tool_execution_end":
            self._show_outcome(
                event["toolCallId"],
                event["toolName"],
                event["result"]["content"],
                failed=event["isError"],
                details=event["result"].get("details"),
            )
        self._app.invalidate()

    def _show_earlier_messages(self) -> None:
        """Those of a session that is continued, as they looked when they were new."""
        for item in self._session.history:
            message = item.message
            if message["role"] == "user":
                self._show_user_message(message, item.extension)
                # What can be typed again, so without the images.
                typed = "".join(
                    b["text"] for b in message["content"] if b["type"] == "text"
                )
                if typed and not item.extension:
                    self._editor.buffer.history.append_string(as_typed(typed))
                continue
            if message["role"] == "assistant":
                for index, block in enumerate(message["content"]):
                    if block["type"] == "text":
                        self._write(index, block["text"])
                    elif block["type"] == "toolCall":
                        ran = item.changed_inputs.get(block["id"], block["arguments"])
                        self._tools[block["id"]] = _describe_call(block["name"], ran)
            elif message["role"] == "toolResult":
                self._show_outcome(
                    message["toolCallId"],
                    message["toolName"],
                    message["content"],
                    failed=message["isError"],
                    details=message.get("details"),
                )
            self._listen({"type": "message_end", "message": message})
        self._tools.clear()
        # The history is only read again after this. The draft stays.
        self._editor.buffer.reset(self._editor.document)
        if self._session.usage["totalTokens"]:
            self._count()

    def _show_user_message(self, message: UserMessage, extension: str | None) -> None:
        text = _text_of(message)
        if extension:
            self._terminal.show(f"\n[{extension}]\n{text}")
        else:
            self._terminal.show("\n> " + text.replace("\n", "\n  "), "bold")

    def _write(self, block: int, delta: str) -> None:
        if self._block is None:
            self._terminal.show("")
        elif block != self._block:
            self._finish_line()
        self._block = block
        self._line += delta
        if "\n" in delta:
            lines, _, self._line = self._line.rpartition("\n")
            self._terminal.show(lines)

    def _finish_line(self) -> None:
        if self._line:
            line, self._line = self._line, ""
            self._terminal.show(line)

    def _show_outcome(
        self,
        call: str,
        name: str,
        content: list[TextContent | ImageContent],
        *,
        failed: bool,
        details: object = None,
    ) -> None:
        what = self._tools.pop(call, name)
        self._progress.pop(call, None)
        # An edit is shown by what it changed, which only its result knows. But only
        # while the result is still the one that edit itself gives: an extension that
        # replaced its text may have wanted to hide the change, and its text is shown.
        text = _text_in(content, "\n")
        diff = _diff(details) if not failed and _is_unchanged(name, text) else None
        self._terminal.show(
            f"\n{'✗' if failed else '✓'} {what}", "ansired" if failed else "ansigreen"
        )
        if diff:
            self._show_diff(diff)
            return
        lines = printable(text).rstrip().split("\n")
        shown = [_shorten(line, 500) for line in lines[-OUTCOME_LINES:]]
        if hidden := len(lines) - len(shown):
            shown.insert(0, f"({hidden} more lines above)")
        self._terminal.show("\n".join(f"  {line}" for line in shown), "dim")

    def _show_diff(self, diff: list[tuple[str, int, str]]) -> None:
        """The lines of a diff, each with its sign, and the first DIFF_LINES of them."""
        shown: StyleAndTextTuples = []
        # A space after the sign always, and the numbers right-aligned below each other.
        width = max((len(str(number)) for _, number, _ in diff), default=0)
        for sign, number, line in diff[:DIFF_LINES]:
            style = "ansired" if sign == "-" else "ansigreen" if sign == "+" else "dim"
            gap = " " * width if sign == "" else f"{number:>{width}}"
            shown.append((style, f"  {sign} {gap} {_shorten(line, 500)}\n"))
        if len(diff) > DIFF_LINES:
            hidden = len(diff) - DIFF_LINES
            shown.append(("dim", f"  ... {hidden} more lines\n"))
        self._terminal.show_styled(shown)

    def _show_error(self, text: str) -> None:
        self._terminal.show(f"\n{text}", "ansired")

    def _count(self) -> None:
        self._tokens = f" · {self._session.usage['totalTokens']:,} tokens"
        self._cost = f" · {self._price()}"

    def _price(self) -> str:
        known = self._session.model.cost is not None
        total = self._session.usage["cost"]["total"]
        return f"${total:.4f}" if known else "unknown cost"

    def _size(self) -> Size:
        return self._terminal.output.get_size()

    def _activity(self) -> StyleAndTextTuples:
        """What happens now. It moves up above the prompt once it is complete."""
        size = self._size()
        # Only the end, so that there is always room for the prompt.
        room = size.columns * max(1, size.rows // 3)
        lines: StyleAndTextTuples = []
        if self._line:
            lines.append(("", _flat(self._line[-room:]) + "\n"))
        steering, follow_up = self._session.get_queue()
        notes = [
            *(_describe_queued("Steering", item) for item in steering),
            *(_describe_queued("Follow-up", item) for item in follow_up),
        ]
        if self._has_queued():
            notes.append("Up to edit")
        # Those that tell what they do come last, where there is room for them.
        for call, what in sorted(
            self._tools.items(), key=lambda item: item[0] in self._progress
        ):
            if progress := self._progress.get(call):
                # A long call must not hide it.
                what = f"{_shorten(_flat(what), size.columns // 2)}: {progress}"
            notes.append(f"… {what}")
        if self._is_compacting:
            notes.append("… Summarizing the older part of the conversation")
        for note in notes[-max(1, size.rows // 3) :]:
            lines.append(("dim", _shorten(_flat(note), size.columns - 1) + "\n"))
        if lines:
            style, text, *_ = lines[-1]
            lines[-1] = (style, text.removesuffix("\n"))
        return lines

    def _statuses(self) -> StyleAndTextTuples:
        """What extensions keep in view, in the order of their keys, as in pi."""
        texts = [text for _, text in sorted(self._dialogs.status.items())]
        return [("dim", " · ".join(map(_flat, texts)))]

    def _status(self) -> StyleAndTextTuples:
        hint = ""
        if self._dialogs.is_open:
            state = "Waiting for you · "
        elif self._is_stopping:
            state = "Stopping, Ctrl-C to not wait for tools · "
            # The session offers that only to whoever sent the prompt.
            state = state if self._prompting else "Stopping · "
        elif self._prompting or not self._session.is_idle:
            started = self._started
            seconds = 0 if started is None else self._dialogs.clock() - started
            state, hint = f"Working {int(seconds)} s", ", Ctrl-C to stop · "
        elif self._running_commands:
            state = "Running a command, Ctrl-C to stop · "
        else:
            state = ""
        model, level = self._session.model, self._session.thinking_level
        used = self._session.context_usage
        tokens, window, percent = used["tokens"], used["contextWindow"], used["percent"]
        context = of_window = ""
        style = "dim"
        if self._cost and tokens is not None:
            context = f" · context {_short_count(tokens)}"
            if window and percent is not None:
                # Rounded down, so that it never shows a limit that is not reached.
                context = f" · context {int(percent)}%"
                of_window = f" of {_short_count(window)}"
                if percent >= 70:
                    style = "ansired" if percent >= 90 else "ansiyellow"
        name = self._session.name
        parts = {
            "state": state,
            "hint": hint,
            "name": printable(f"{name} · ") if name else "",
            "model": printable(f"{model.provider}/{model.id}"),
            "level": "" if level == "off" else f" · {level}",
            "context": context,
            "of_window": of_window,
            "tokens": self._tokens,
            "cost": self._cost,
            "stashed": f" · {len(self._stashed)} stashed" if self._stashed else "",
        }
        # The least important first. What is still too long then is cut off.
        for part in (
            "tokens",
            "cost",
            "name",
            "level",
            "of_window",
            "stashed",
            "hint",
            "context",
        ):
            if get_cwidth("".join(parts.values())) <= self._size().columns:
                break
            parts[part] = " · " if part == "hint" and hint else ""
        return [
            (style if part in ("context", "of_window") else "dim", text)
            for part, text in parts.items()
        ]


def _short_count(count: int) -> str:
    """As in pi's footer: 950, 4.6k, 46k, 1.0M."""
    if count < 1000:
        return str(count)
    if count < 1_000_000:
        return f"{count / 1000:.{int(count < 10_000)}f}k"
    return f"{count / 1_000_000:.{int(count < 10_000_000)}f}M"


def _replace_all(buffer: Buffer) -> None:
    """Let a choice replace the draft to its end, also if the cursor is further left."""
    if (state := buffer.complete_state) and state.complete_index is None:
        state.original_document = Document(state.original_document.text)


def _cancel(task: asyncio.Task[None]) -> None:
    if task.cancelling():
        # Not at once, because two cancels at the same time count as one.
        asyncio.get_running_loop().call_soon(task.cancel)
    else:
        task.cancel()


def _text_in(content: list[TextContent | ImageContent], separator: str = "") -> str:
    """What to show of a message. With an image, each block is on a line of its own."""
    if any(block["type"] == "image" for block in content):
        separator = "\n"
    return separator.join(
        f"[image: {block['mimeType']}]" if block["type"] == "image" else block["text"]
        for block in content
    )


def _text_of(message: UserMessage) -> str:
    return as_typed(_text_in(message["content"]))


def _describe_queued(what: str, item: HistoryItem) -> str:
    sender = f" from {item.extension}" if item.extension else ""
    return f"{what}{sender}: {_text_of(cast(UserMessage, item.message))}"


def _flat(text: str) -> str:
    return " ".join(printable(text).expandtabs(4).split("\n"))


DIFF_LINE = re.compile(r"([-+ ]) *([0-9]{1,18})(?: (.*))?", re.DOTALL)
"""A sign, the number of the line, and its text."""

DONE = re.compile(r"Successfully replaced \d+ block\(s\) in .+\.$")
"""What the built-in edit says of a change that it made."""


def _is_unchanged(name: str, text: str) -> bool:
    """Whether the text of a result is still the one that the built-in edit gives."""
    return name == "edit" and DONE.fullmatch(text) is not None


def _diff(details: object) -> list[tuple[str, int, str]] | None:
    """What to show for each line of the diff of an edit, if it has one.

    As pi stores it: a sign, the number of the line and its text, with " ..." where
    lines are left out, which is line 0 here. The signs stay, so that it can be read
    without colour.
    """
    if not isinstance(details, dict):
        return None
    diff = details.get("diff")
    if not isinstance(diff, str):
        return None
    found: list[tuple[str, int, str]] = []
    for line in diff.split("\n"):
        if match := DIFF_LINE.fullmatch(line):
            found.append((match[1], int(match[2]), _flat(match[3] or "")))
        elif line.strip() == "...":
            found.append(("", 0, "..."))
    return found or None


def _describe_call(name: str, arguments: dict[str, object]) -> str:
    """The first argument, such as the command or the path, and the start of the rest.

    A write is shown by its path and how many lines it has: its content is in the file,
    and an edit by what it changed once it has run. The path is found by its name,
    whatever order the model sent the arguments in. Without one, or with one that is
    no text, the call is shown as any other is.
    """
    texts = [
        value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        for value in arguments.values()
    ]
    path = arguments.get("path")
    if isinstance(path, str) and path:
        if name == "write" and isinstance(arguments.get("content"), str):
            content = cast(str, arguments["content"])
            lines = content.count("\n") + (not content.endswith("\n") and bool(content))
            return f"{name} {_shorten(path, 1000)} · {lines} line{'s' if lines != 1 else ''}"
        if name == "edit" and isinstance(arguments.get("edits"), list):
            # What it changes is shown once it has run; the input would only repeat it.
            return f"{name} {_shorten(path, 1000)}"
    parts = [_shorten(text, 1000) for text in texts[:1]]
    for key, text in list(zip(arguments, texts, strict=True))[1:]:
        parts.append(f"{key}={_shorten(_flat(text), 60)}")
    return " ".join([name, *parts])
