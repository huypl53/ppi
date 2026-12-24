"""The conversation in the terminal. It uses the SDK like any other application."""

import asyncio
import codecs
import json
import os
import select
import signal
import sys
import termios
import threading
import time
from collections import deque
from collections.abc import Callable, Coroutine
from contextlib import suppress
from importlib.metadata import version
from typing import Literal, NamedTuple, TextIO

from prompt_toolkit.application import Application
from prompt_toolkit.completion import ConditionalCompleter, WordCompleter
from prompt_toolkit.data_structures import Size
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.input.vt100 import Vt100Input
from prompt_toolkit.key_binding import KeyBindings, KeyPress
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
from prompt_toolkit.widgets import TextArea

from ppi import AgentEvent, AgentSession, CompactionError, PpiError, TextContent
from ppi.cli import printable

DOUBLE_PRESS_SECONDS = 0.5
"""How soon a second Ctrl-C has to follow to leave, as in pi."""

STOP_SECONDS = 1.0
"""How long after the end of a run Ctrl-C still belongs to stopping it."""

RESIZE_SECONDS = 0.3
"""How long the window must keep its size. Tmux says up to 0.25 s late what it is."""

PRINTED_PARTS = 100
"""How much output of extensions can wait to be shown, in parts of up to 64 KiB."""

OUTCOME_LINES = 5
"""How much of the output of a tool is shown. The model and the session get it all."""

KEYS = {
    "Enter": "Send the message. During an answer, it steers the agent",
    "Alt-Enter": "During an answer, send the message once the agent is done",
    "Ctrl-J": "Start a new line",
    "Up, Down": "Go through earlier messages",
    "Ctrl-C": "Stop the agent, and once more to not wait for its tools",
    "": "When it is idle: clear the message, and twice in a row to leave",
    "Ctrl-D": "Leave, if the message is empty",
}


def _shorten(text: str, length: int) -> str:
    return text if len(text) <= length else text[: length - 1] + "…"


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
        self.renderer = _Renderer(Style([]), self.output)
        self.app: Application[None] | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        """The event loop, once `app` runs in it."""
        self._modes = termios.tcgetattr(self.input.fileno())
        self._stderr = os.dup(2)
        self._closed = False
        self._waiting: StyleAndTextTuples = []
        """What `show` got while the window changed its size."""
        # shortcut: drops the oldest output if a program prints faster than the terminal
        # shows it. Write it to a file if that matters.
        self._printed: deque[str] = deque()
        # Each is written by one thread only, so that no lock can stop a signal handler.
        self._dropped = self._dropped_shown = 0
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
        self._waiting.append((style, printable(text + "\n")))
        self.show_waiting()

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
        self.show_waiting()
        self._show_printed()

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
        if len(self._printed) >= PRINTED_PARTS:
            with suppress(IndexError):
                self._dropped += self._printed.popleft().count("\n") + 1
        self._printed.append(text)
        if loop := self.loop:
            # It may have ended just now. Then close() shows the rest.
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(self._show_printed)
        elif not self._closed:
            self._show_printed()

    def _show_printed(self) -> None:
        try:
            if dropped := self._dropped - self._dropped_shown:
                self._dropped_shown += dropped
                self.show(f"({dropped} lines dropped)", "dim")
            while self._printed:
                self.show(self._printed.popleft(), "dim")
        except Exception as error:
            if not self.app or not self.app.is_running:
                raise
            # The event loop would print it, we would fail to show that, and so on.
            if not self.app.is_done:
                self.app.exit(exception=error)


class Command(NamedTuple):
    description: str
    run: Callable[[str], None]
    """Gets what follows the name."""


class Conversation:
    """Shows one session, and sends it what the user types."""

    def __init__(self, terminal: Terminal, session: AgentSession) -> None:
        self.commands = {
            "/compact": Command(
                "Summarize the older part. What follows says what matters",
                self._compact,
            ),
            "/help": Command("Show the commands and keys", lambda _: self._help()),
            "/quit": Command("Leave", lambda _: self._quit()),
        }
        self._terminal = terminal
        self._session = session
        self._prompting: asyncio.Task[None] | None = None
        """Runs the agent for a message of the user."""
        self._waiting: asyncio.Task[None] | None = None
        """Waits for the end of a run that an extension started."""
        self._aborting: asyncio.Task[None] | None = None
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
        self._cost = ""

        self._editor = TextArea(
            prompt="> ",
            height=lambda: Dimension(min=1, max=max(1, self._size().rows // 2)),
            dont_extend_height=True,
            completer=ConditionalCompleter(
                WordCompleter(
                    lambda: list(self.commands),
                    meta_dict={
                        name: command.description
                        for name, command in self.commands.items()
                    },
                    sentence=True,
                ),
                Condition(lambda: self._editor.text.startswith("/")),
            ),
        )
        activity = Window(
            FormattedTextControl(self._activity),
            wrap_lines=True,
            dont_extend_height=True,
        )
        self._app: Application[None] = Application(
            Layout(
                HSplit(
                    [
                        ConditionalContainer(
                            activity, Condition(lambda: bool(self._activity()))
                        ),
                        Window(height=1),
                        self._editor,
                        CompletionsMenu(max_height=8),
                        Window(FormattedTextControl(self._status), height=1),
                    ],
                    align=VerticalAlign.TOP,
                )
            ),
            key_bindings=self._keys(),
            input=terminal.input,
            output=terminal.output,
            erase_when_done=True,
        )
        terminal.renderer.style = self._app.renderer.style
        self._app.renderer = terminal.renderer
        self._app.before_render += lambda _: terminal.show_waiting()

    async def run(self) -> int:
        """Talk until the user leaves, and return the exit status."""
        loop = asyncio.get_running_loop()
        if signal.getsignal(signal.SIGINT) != signal.SIG_IGN:
            # The key does not send it while we read the keyboard, but others may.
            loop.add_signal_handler(signal.SIGINT, self._interrupt)
        self._session.subscribe(self._listen)
        self._terminal.show(f"ppi {version('ppi-agent')}. /help lists the commands.")
        self._show_earlier_messages()
        self._terminal.app, self._terminal.loop = self._app, loop
        if not self._session.is_idle:
            self._wait_for_extension()
        try:
            await self._app.run_async(handle_sigint=False, set_exception_handler=False)
        except EOFError:
            # The terminal has gone.
            return 128 + signal.SIGHUP
        finally:
            while self._prompting and not self._prompting.done():
                self._prompting.cancel()
                # A second signal, which cancels us, does not wait for the tools.
                with suppress(asyncio.CancelledError):
                    await asyncio.wait([self._prompting])
        return 0

    def _keys(self) -> KeyBindings:
        keys = KeyBindings()
        buffer = self._editor.buffer

        @keys.add("enter")
        def _(_: object) -> None:
            self._submit("steer")

        @keys.add("escape", "enter")
        def _(_: object) -> None:
            self._submit("followUp")

        @keys.add("tab")
        def _(_: object) -> None:
            if buffer.complete_state:
                buffer.complete_next()
            elif buffer.text and (name := self._command(buffer.text)):
                # The menu is not there yet.
                buffer.text = name
                buffer.cursor_position = len(name)

        @keys.add("c-j")
        def _(_: object) -> None:
            buffer.insert_text("\n")

        @keys.add("c-c")
        def _(_: object) -> None:
            self._interrupt()

        @keys.add("c-d", filter=Condition(lambda: not buffer.text))
        def _(_: object) -> None:
            self._quit()

        return keys

    def _command(self, text: str) -> str | None:
        """The command that it names. As in pi, the start of the name is enough.

        Not if more follows, because that can also be a message about a path.
        """
        first = text.split(maxsplit=1)[0]
        if first in self.commands:
            return first
        return next((name for name in self.commands if name.startswith(text)), None)

    def _submit(self, behavior: Literal["steer", "followUp"]) -> None:
        buffer = self._editor.buffer
        text = buffer.text.strip()
        if not text:
            return
        buffer.append_to_history()
        buffer.reset()
        if name := self._command(text):
            self.commands[name].run(text.partition(name)[2].strip())
            return
        self._start(self._session.prompt(text, streaming_behavior=behavior))

    def _start(self, work: Coroutine[None, None, object]) -> None:
        # At once, because Ctrl-C can come before the event loop would start it.
        loop = asyncio.get_running_loop()
        task = asyncio.Task(self._finish(work), loop=loop, eager_start=True)
        if not task.done():
            self._prompting = task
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

    def _wait_for_extension(self) -> None:
        """See to the end of a run that an extension started."""

        async def wait() -> None:
            await self._session.wait_for_idle()
            self._waiting = None
            self._end_run()

        if not self._prompting and not self._waiting:
            self._waiting = asyncio.create_task(wait())

    def _end_run(self) -> None:
        self._is_stopping = False
        self._is_compacting = False
        if not self._session.is_idle:
            # An extension, or the user, has already started another one.
            self._wait_for_extension()
            return
        self._finish_line()
        self._tools.clear()
        self._progress.clear()
        self._stopped = time.monotonic()
        self._give_back()
        self._app.invalidate()

    def _give_back(self) -> None:
        """As in pi, the user decides again about what has not been sent."""
        steering = self._session.get_steering_messages()
        if texts := [*steering, *self._session.get_follow_up_messages()]:
            # shortcut: drops what extensions have queued as well. Take only the user's
            # messages out once the session offers that.
            self._session.clear_queue()
            texts += [self._editor.text] if self._editor.text.strip() else []
            self._editor.text = "\n\n".join(texts)
            self._editor.buffer.cursor_position = len(self._editor.text)

    def _interrupt(self) -> None:
        now = time.monotonic()
        if self._prompting or not self._session.is_idle:
            self._is_stopping = True
            self._give_back()
            if not self._prompting:
                self._wait_for_extension()
                self._aborting = asyncio.create_task(self._session.abort())
            elif self._prompting.cancelling():
                # Not at once, because two cancels at the same time count as one.
                asyncio.get_running_loop().call_soon(self._prompting.cancel)
            else:
                self._prompting.cancel()
            self._app.invalidate()
        elif now - self._stopped < STOP_SECONDS:
            self._stopped = now
        elif now - self._cleared < DOUBLE_PRESS_SECONDS:
            self._quit()
        else:
            self._cleared = now
            self._editor.buffer.reset()

    def _quit(self) -> None:
        if self._app.is_running and not self._app.is_done:
            self._app.exit()

    def _compact(self, instructions: str) -> None:
        self._start(self._session.compact(instructions or None))

    def _help(self) -> None:
        commands = {
            name: command.description for name, command in self.commands.items()
        }
        lines = [f"{name:<11}{text}" for name, text in (commands | KEYS).items()]
        self._terminal.show("\n" + "\n".join(lines))

    def _listen(self, event: AgentEvent) -> None:
        if event["type"] == "message_update":
            update = event["assistantMessageEvent"]
            self._write(update["contentIndex"], update["delta"])
        elif event["type"] == "message_end":
            message = event["message"]
            if message["role"] == "user":
                text = "".join(block["text"] for block in message["content"])
                self._terminal.show("\n> " + text.replace("\n", "\n  "), "bold")
            elif message["role"] == "custom" and message["display"]:
                text = "".join(block["text"] for block in message["content"])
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
            text = "".join(part["text"] for part in event["partialResult"]["content"])
            self._progress[event["toolCallId"]] = text.strip().split("\n")[-1]
        elif event["type"] == "tool_execution_end":
            self._show_outcome(
                event["toolCallId"],
                event["toolName"],
                event["result"]["content"],
                failed=event["isError"],
            )
        self._app.invalidate()

    def _show_earlier_messages(self) -> None:
        """Those of a session that is continued, as they looked when they were new."""
        for message in self._session.messages:
            if message["role"] == "user":
                text = "".join(block["text"] for block in message["content"])
                self._editor.buffer.history.append_string(text)
            elif message["role"] == "assistant":
                for index, block in enumerate(message["content"]):
                    if block["type"] == "text":
                        self._write(index, block["text"])
                    elif block["type"] == "toolCall":
                        what = _describe_call(block["name"], block["arguments"])
                        self._tools[block["id"]] = what
            elif message["role"] == "toolResult":
                self._show_outcome(
                    message["toolCallId"],
                    message["toolName"],
                    message["content"],
                    failed=message["isError"],
                )
            self._listen({"type": "message_end", "message": message})
        self._tools.clear()
        if self._session.usage["totalTokens"]:
            self._count()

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
        self, call: str, name: str, content: list[TextContent], *, failed: bool
    ) -> None:
        what = self._tools.pop(call, name)
        self._progress.pop(call, None)
        self._terminal.show(
            f"\n{'✗' if failed else '✓'} {what}", "ansired" if failed else "ansigreen"
        )
        text = "".join(part["text"] for part in content)
        lines = printable(text).rstrip().split("\n")
        shown = [_shorten(line, 500) for line in lines[-OUTCOME_LINES:]]
        if hidden := len(lines) - len(shown):
            shown.insert(0, f"({hidden} more lines above)")
        self._terminal.show("\n".join(f"  {line}" for line in shown), "dim")

    def _show_error(self, text: str) -> None:
        self._terminal.show(f"\n{text}", "ansired")

    def _count(self) -> None:
        usage = self._session.usage
        known = self._session.model.cost is not None
        cost = f"${usage['cost']['total']:.4f}" if known else "unknown cost"
        self._cost = f" · {usage['totalTokens']:,} tokens · {cost}"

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
        notes = [
            *(f"Steering: {text}" for text in self._session.get_steering_messages()),
            *(f"Follow-up: {text}" for text in self._session.get_follow_up_messages()),
        ]
        for call, what in self._tools.items():
            progress = self._progress.get(call)
            notes.append(f"… {what}" + (f": {progress}" if progress else ""))
        if self._is_compacting:
            notes.append("… Summarizing the older part of the conversation")
        for note in notes[-max(1, size.rows // 3) :]:
            lines.append(("dim", _shorten(_flat(note), size.columns - 1) + "\n"))
        if lines:
            style, text, *_ = lines[-1]
            lines[-1] = (style, text.removesuffix("\n"))
        return lines

    def _status(self) -> StyleAndTextTuples:
        if self._is_stopping:
            state = "Stopping, Ctrl-C to not wait for tools · "
            # The session offers that only to whoever sent the prompt.
            state = state if self._prompting else "Stopping · "
        elif self._prompting or not self._session.is_idle:
            state = "Working, Ctrl-C to stop · "
        else:
            state = ""
        model = self._session.model
        if name := self._session.name:
            state += f"{name} · "
        return [("dim", printable(f"{state}{model.provider}/{model.id}{self._cost}"))]


def _flat(text: str) -> str:
    return " ".join(printable(text).expandtabs(4).split("\n"))


def _describe_call(name: str, arguments: dict[str, object]) -> str:
    """The first argument, such as the command or the path, and the start of the rest."""
    texts = [
        value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        for value in arguments.values()
    ]
    parts = [_shorten(text, 1000) for text in texts[:1]]
    for key, text in list(zip(arguments, texts, strict=True))[1:]:
        parts.append(f"{key}={_shorten(_flat(text), 60)}")
    return " ".join([name, *parts])
