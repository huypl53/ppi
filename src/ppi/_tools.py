"""The built-in tools, independent of the model provider and of the agent loop."""

import asyncio
import codecs
import os
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import Any, BinaryIO, Literal, NamedTuple, cast

from ppi import _changes
from ppi._contract import (
    RegisteredTool,
    ToolContext,
    ToolError,
    ToolOutput,
    define_tool,
    json_copy,
)
from ppi._signal import CancelSignal
from ppi._types import Message, Tool, ToolCall, describe

MAX_LINES = 2000
MAX_BYTES = 50 * 1024
MAX_TIMEOUT = 2_147_483.647
"""In seconds, the same as in pi."""

HUNG_CHANGE = (
    "The change had begun, but did not finish in time after the abort. It may still take "
    "effect: read the file before you go on."
)

IDLE_SECONDS = 0.1
"""How long the output must be silent, once the shell has exited, to count as over."""

MAX_CAPTURE = 128 * 1024 * 1024
"""How many bytes of its output, and of its errors, a command of an extension may write."""

TERM_SECONDS = 1.0
"""How long such a command has to clean up. A tool that is interrupted has two seconds."""


def _builtin(
    declaration: Tool,
    snippet: str,
    run: Callable[..., Awaitable[ToolOutput]],
    guidelines: list[str] | tuple[str, ...] = (),
    *,
    changes_files: bool = False,
) -> RegisteredTool:
    async def call(arguments: dict[str, object], ctx: ToolContext) -> ToolOutput:
        # As in pi, what the schema does not name is ignored.
        known = declaration["parameters"]["properties"]
        given = {key: value for key, value in arguments.items() if key in known}
        return await run(ctx.cwd, ctx.signal, **given)

    tool = define_tool(
        call,
        **declaration,
        prompt_snippet=snippet,
        prompt_guidelines=guidelines,
        sequential=False,
    )
    return replace(tool, changes_files=changes_files)


def with_missing_results(messages: list[Message]) -> list[Message]:
    """The conversation as providers accept it, with a result for every call.

    A call has none if its prompt ended before the tools did, as in a crash. As in pi,
    a failed or aborted answer is left out, and so are its calls, which never ran, and
    results that a session file has for them.
    """
    complete: list[Message] = []
    waiting: dict[str, ToolCall] = {}

    def fill() -> None:
        for call in waiting.values():
            complete.append(
                {
                    "role": "toolResult",
                    "toolCallId": call["id"],
                    "toolName": call["name"],
                    "content": [{"type": "text", "text": "No result provided"}],
                    "isError": True,
                    "timestamp": time.time_ns() // 1_000_000,
                }
            )
        waiting.clear()

    for message in messages:
        if message["role"] == "toolResult":
            if not waiting.pop(message["toolCallId"], None):
                continue
        else:
            fill()
        if message["role"] == "assistant":
            if message["stopReason"] in ("error", "aborted"):
                continue
            for block in message["content"]:
                if block["type"] == "toolCall":
                    waiting[block["id"]] = block
        complete.append(message)
    fill()
    return complete


async def _read(
    cwd: str,
    signal: CancelSignal,
    path: str,
    offset: float | None = None,
    limit: float | None = None,
) -> str:
    if limit is not None and limit < 0:
        raise ToolError("Invalid limit: must not be negative")
    start = max(int(offset or 1) - 1, 0)
    end = None if limit is None else start + int(limit)

    shown: list[str] = []
    size = 0
    count = 0
    cut = ""
    ends_with_newline = True
    with await asyncio.to_thread(_open, cwd, path) as stream:
        # shortcut: holds each line whole, read it in pieces if gigabyte lines matter.
        while lines := await asyncio.to_thread(stream.readlines, 1 << 20):
            if signal.cancelled:
                raise ToolError("Operation aborted")
            ends_with_newline = lines[-1].endswith(b"\n")
            for line in lines:
                if start <= count and (end is None or count < end) and not cut:
                    text = line.removesuffix(b"\n").decode("utf-8", "replace")
                    length = len(text.encode()) + bool(shown)
                    if len(shown) == MAX_LINES:
                        cut = "."
                    elif size + length <= MAX_BYTES:
                        shown.append(text)
                        size += length
                    elif shown:
                        cut = f" ({_size(MAX_BYTES)} limit)."
                    else:
                        cut = _size(length)
                count += 1
    if ends_with_newline:
        # As in pi, the newline at the end starts one more line, which is empty. It is
        # not worth a notice if only that line does not fit.
        if start <= count and (end is None or count < end) and not cut:
            shown.append("")
        count += 1

    if start >= count:
        raise ToolError(f"Offset {offset} is beyond end of file ({count} lines total)")
    if cut and not shown:
        return (
            f"[Line {start + 1} is {cut}, exceeds {_size(MAX_BYTES)} limit. Use bash: "
            f"sed -n '{start + 1}p' {shlex.quote(str(stream.name))} | head -c {MAX_BYTES}]"
        )
    content = "\n".join(shown)
    last = start + len(shown)
    if cut:
        return (
            f"{content}\n\n[Showing lines {start + 1}-{last} of {count}{cut} "
            f"Use offset={last + 1} to continue.]"
        )
    if end is not None and end < count:
        return (
            f"{content}\n\n[{count - end} more lines in file. "
            f"Use offset={end + 1} to continue.]"
        )
    return content


def _open(cwd: str, name: str) -> BinaryIO:
    path = _changes.locate(cwd, name)
    # Anything else, such as a pipe or a terminal, could keep us waiting forever.
    if path.exists() and not path.is_file():
        raise ToolError(f"{path} is not a regular file. Use bash to look at it.")
    return path.open("rb")


async def _bash(
    cwd: str,
    signal: CancelSignal,
    command: str,
    timeout: float | None = None,  # noqa: ASYNC109, the model sets it
) -> str:
    if timeout is not None and not timeout > 0:
        raise ToolError("Invalid timeout: must be more than 0 seconds")
    if timeout is not None and timeout > MAX_TIMEOUT:
        raise ToolError(f"Invalid timeout: maximum is {MAX_TIMEOUT} seconds")
    output = _Output()
    shell = shutil.which("/bin/bash") or shutil.which("bash") or "sh"
    try:
        ended = await _run_process(
            [shell, "-c", command], cwd, [signal], timeout, output
        )
    except asyncio.CancelledError:
        # Given up while cleaning up, so nobody will read the result that names the file.
        output.close()
        output.delete()
        raise
    finally:
        output.close()

    text = output.text()
    if ended.how in ("stopped", "cancelled"):
        raise ToolError(f"{text}\n\nCommand aborted" if text else "Command aborted")
    if ended.how == "timed out":
        timed_out = f"Command timed out after {timeout} seconds"
        if ended.had_exited:
            timed_out += (
                f". The shell itself exited with code {ended.status}, but processes it "
                "left in the background kept writing output."
            )
        raise ToolError(f"{text}\n\n{timed_out}" if text else timed_out)
    text = text or "(no output)"
    if ended.status:
        raise ToolError(f"{text}\n\nCommand exited with code {_code(ended.status)}")
    return text


def _code(status: int) -> int:
    # A command that a signal ended counts as 128 and the signal, as shells do it.
    return status if status >= 0 else 128 - status


@dataclass(frozen=True)
class ExecResult:
    """How a command ended that an extension ran."""

    stdout: str
    stderr: str
    code: int
    """The exit code, or 128 and the number of the signal that ended the command."""
    killed: bool
    """Whether ppi ended it: after the timeout, the signal, or too much output."""
    truncated: bool
    """Whether there was too much output, so that some is missing."""


async def execute(
    args: list[str],
    cwd: str,
    signal: CancelSignal | None,
    timeout: float | None,  # noqa: ASYNC109, the extension sets it
) -> ExecResult:
    full = CancelSignal()
    out, err = _Capture(full), _Capture(full)
    stops = [full, signal] if signal else [full]
    try:
        ended = await _run_process(
            args, cwd, stops, timeout, out, err, term_seconds=TERM_SECONDS
        )
    except (OSError, ValueError) as error:
        # As in pi, a command that cannot be started is one that failed.
        return ExecResult("", describe(error), 1, killed=False, truncated=False)
    if ended.how == "cancelled":
        raise asyncio.CancelledError
    return ExecResult(
        out.data.decode("utf-8", "replace"),
        err.data.decode("utf-8", "replace"),
        # Output that is incomplete must not look like a success.
        _code(ended.status) or int(full.cancelled),
        killed=ended.how != "exited",
        truncated=full.cancelled,
    )


class _Capture:
    """Keeps output in memory, up to a limit."""

    def __init__(self, full: CancelSignal) -> None:
        self.data = bytearray()
        self.size = 0
        self._full = full

    def add(self, data: bytes) -> None:
        self.size += len(data)
        self.data += data[: MAX_CAPTURE - len(self.data)]
        if self.size > MAX_CAPTURE:
            self._full._set()


class _Ended(NamedTuple):
    status: int
    how: Literal["exited", "timed out", "stopped", "cancelled"]
    had_exited: bool
    """Whether the process itself was over, though others still wrote its output."""


async def _run_process(
    args: list[str],
    cwd: str,
    stops: list[CancelSignal],
    timeout: float | None,  # noqa: ASYNC109, the caller passes it on
    out: "_Output | _Capture",
    err: "_Output | _Capture | None" = None,
    *,
    term_seconds: float = 0,
) -> _Ended:
    """Run a program, and end it with all it started if it takes too long or must stop.

    Without `err`, its errors are part of `out`. With `term_seconds` it gets SIGTERM and
    that time to clean up, before SIGKILL.
    """
    loop = asyncio.get_running_loop()
    ended = asyncio.Event()
    exited = asyncio.Event()
    # Our own pipes, because on some Python versions a process with asyncio's pipes does
    # not count as finished while a background process still holds them.
    sinks = {}
    write_ends = []
    for sink in (out, err) if err else (out,):
        read_end, write_end = os.pipe()
        sinks[read_end] = sink
        write_ends.append(write_end)
    reading = set(sinks)

    def receive(read_end: int) -> None:
        if data := os.read(read_end, 1 << 16):
            sinks[read_end].add(data)
        else:
            loop.remove_reader(read_end)
            reading.remove(read_end)
            if not reading:
                ended.set()

    def reap() -> None:
        process.wait()
        # The event loop is gone if it did not wait for us.
        with suppress(RuntimeError):
            loop.call_soon_threadsafe(exited.set)

    async def finish() -> None:
        await exited.wait()
        size, before = 0, -1
        while not ended.is_set() and size != before:
            before = size
            await _wait(ended)
            size = sum(sink.size for sink in sinks.values())

    try:
        # Not asyncio's way to start it, which loses the process if it is cancelled.
        process = subprocess.Popen(  # noqa: ASYNC220
            args,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=write_ends[0],
            stderr=write_ends[1] if err else subprocess.STDOUT,
            start_new_session=True,
        )
    except BaseException:
        for read_end in sinks:
            os.close(read_end)
        raise
    finally:
        for write_end in write_ends:
            os.close(write_end)
    threading.Thread(target=reap, daemon=True).start()
    for read_end in sinks:
        loop.add_reader(read_end, receive, read_end)
    finishing = asyncio.create_task(finish())
    stopping = [asyncio.create_task(stop.wait()) for stop in stops]
    how: Literal["exited", "timed out", "stopped", "cancelled"] = "exited"
    try:
        try:
            await asyncio.wait(
                [finishing, *stopping],
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not finishing.done():
                is_stopped = any(stop.cancelled for stop in stops)
                how = "stopped" if is_stopped else "timed out"
                if term_seconds:
                    # What macOS says about zombies counts as gone, too.
                    with suppress(ProcessLookupError, PermissionError):
                        os.killpg(process.pid, signal.SIGTERM)
                    with suppress(TimeoutError):
                        await asyncio.wait_for(exited.wait(), term_seconds)
        except asyncio.CancelledError:
            # The event loop is shutting down, which ends every task at once, or the
            # caller has been given up.
            how = "cancelled"
        finally:
            for task in (finishing, *stopping):
                task.cancel()
            had_exited = process.returncode is not None
            # As in pi, a command that ends by itself leaves its background processes
            # running, for later commands to use.
            alive = how != "exited" and _kill_group(process.pid)
            await exited.wait()
            # Again, because macOS misses a process that is just being forked. Bounded,
            # because nothing can end a process that hangs in the kernel.
            for _ in range(100):
                if not alive:
                    break
                await asyncio.sleep(0.01)
                alive = _kill_group(process.pid)
            if how != "exited":
                await _wait(ended)
    finally:
        for read_end in sinks:
            loop.remove_reader(read_end)
            os.close(read_end)
    return _Ended(process.returncode or 0, how, had_exited)


async def _wait(event: asyncio.Event) -> None:
    with suppress(TimeoutError):
        await asyncio.wait_for(event.wait(), IDLE_SECONDS)


def _kill_group(pid: int) -> bool:
    """Returns whether there was anything left to kill."""
    # Stopped first, as in pi: macOS signals one process after another, and a shell that
    # sees its child die could start the next command.
    for number in (signal.SIGSTOP, signal.SIGKILL):
        try:
            os.killpg(pid, number)
        except ProcessLookupError:
            return False
        except PermissionError:
            # What macOS says if only zombies are left, which are gone in a moment.
            return True
    return True


class _Output:
    """Keeps the end of a command's output, and saves all of it once that is not all."""

    def __init__(self, note: str | None = None) -> None:
        """`note` says where the full output is, so that none is saved here."""
        self.size = 0
        self._newlines = 0
        self._end = b""
        self._unsaved = b""
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._file: BinaryIO | None = None
        self._saved = note

    def add(self, data: bytes, *, final: bool = False) -> None:
        # What the model sees is always valid text, and the saved copy is what came.
        text = self._decoder.decode(data, final).encode()
        self.size += len(text)
        self._newlines += text.count(b"\n")
        self._end = (self._end + text)[-2 * MAX_BYTES :]
        if self._saved is None:
            self._unsaved += data
        if self._file:
            self._save(data)
        elif self._saved is None and self._is_long():
            try:
                # Only the owner can read it, and nobody deletes it, as in pi.
                descriptor, path = tempfile.mkstemp(prefix="ppi-bash-", suffix=".log")
            except OSError as error:
                self._fail(error)
            else:
                self._file = os.fdopen(descriptor, "wb", buffering=0)
                self._saved = f"Full output: {path}"
                self._save(self._unsaved)
            self._unsaved = b""

    def close(self) -> None:
        self.add(b"", final=True)
        if self._file:
            self._file.close()

    def text(self) -> str:
        if not self._is_long():
            return self._end.decode()
        end = self._end.removesuffix(b"\n")
        kept = end[-MAX_BYTES:]
        lines = kept.split(b"\n")
        note = "."
        # The first line is cut, unless the limit fell between two lines. It is shown
        # only if there is nothing else to show.
        partial = len(kept) < len(end) and end[-MAX_BYTES - 1 : -MAX_BYTES] != b"\n"
        if partial and b"".join(lines[1:]).strip():
            del lines[0]
            partial = False
        if len(lines) > MAX_LINES:
            lines = lines[-MAX_LINES:]
        else:
            note = f" ({_size(MAX_BYTES)} limit)."
        total = self._lines()
        first = total - len(lines) + 1
        showing = f"lines {first}-{total} of {total}{note}"
        if partial:
            showing = f"last {_size(len(kept))} of line {first}."
        # Ignored are the bytes of a character that was cut in two.
        text = b"\n".join(lines).decode("utf-8", "ignore")
        showing = f"{showing} {self._saved or ''}".rstrip()
        return f"{text}\n\n[Showing {showing}]"

    def _lines(self) -> int:
        return self._newlines + (not self._end.endswith(b"\n"))

    def _is_long(self) -> bool:
        return self.size > MAX_BYTES or self._lines() > MAX_LINES

    def _save(self, data: bytes) -> None:
        assert self._file
        try:
            rest = memoryview(data)
            while rest:
                rest = rest[self._file.write(rest) :]
        except OSError as error:
            # Half a copy would pass for the full output.
            self.delete()
            self._fail(error)

    def delete(self) -> None:
        """Delete the full copy, if there is one."""
        if self._file and self._saved:
            self._file.close()
            self._file = None
            with suppress(OSError):
                os.unlink(self._saved.removeprefix("Full output: "))

    def _fail(self, error: OSError) -> None:
        self._saved = f"Could not save the full output: {error.strerror or error}"


def truncate_output(text: str, note: str) -> str:
    """Shorten a text for the model as `bash` does with its output.

    That leaves the last 2000 lines or 50KB, whichever is less. If something is missing,
    the text then ends with which lines are shown, and with `note`, which should say where
    the rest is.
    """
    output = _Output(note)
    output.add(text.encode(errors="replace"), final=True)
    return output.text()


def _size(count: int) -> str:
    if count < 1024 * 1024:
        return f"{count / 1024:.1f}KB"
    return f"{count / 1024 / 1024:.1f}MB"


TOOLS = {
    tool.declaration["name"]: tool
    for tool in [
        _builtin(
            declaration={
                "name": "read",
                "description": "Read the contents of a text file. Output is truncated to "
                f"{MAX_LINES} lines or {MAX_BYTES // 1024}KB (whichever is hit first). "
                "Use offset/limit for large files. When you need the full file, "
                "continue with offset until complete.",
                "parameters": {
                    "type": "object",
                    "required": ["path"],
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path to the file to read (relative or "
                            "absolute)",
                        },
                        "offset": {
                            "type": "number",
                            "description": "Line number to start reading from "
                            "(1-indexed)",
                        },
                        "limit": {
                            "type": "number",
                            "description": "Maximum number of lines to read",
                        },
                    },
                },
            },
            snippet="Read file contents",
            guidelines=["Use read to examine files instead of cat or sed."],
            run=_read,
        ),
        _builtin(
            declaration={
                "name": "bash",
                "description": "Execute a bash command in the current working directory. "
                "Returns stdout and stderr. Output is truncated to last "
                f"{MAX_LINES} lines or {MAX_BYTES // 1024}KB (whichever is hit first). "
                "If truncated, full output is saved to a temp file. Optionally provide "
                "a timeout in seconds.",
                "parameters": {
                    "type": "object",
                    "required": ["command"],
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "Shell command to execute",
                        },
                        "timeout": {
                            "type": "number",
                            "description": "Timeout in seconds (optional, no default "
                            "timeout)",
                        },
                    },
                },
            },
            snippet="Execute bash commands (ls, grep, find, etc.)",
            run=_bash,
        ),
        _builtin(
            declaration=_changes.EDIT,
            snippet="Make precise file edits with exact text replacement, including "
            "multiple disjoint edits in one call",
            guidelines=[
                "Use edit for targeted changes. Batch changes to one file in a single "
                "call.",
                "Each edits[].oldText must exactly and uniquely match the original file. "
                "Keep matches short and non-overlapping; merge nearby changes without "
                "including large unchanged regions.",
            ],
            run=_changes.edit,
            changes_files=True,
        ),
        _builtin(
            declaration=_changes.WRITE,
            snippet="Create or overwrite files",
            guidelines=["Use write only for new files or complete rewrites."],
            run=_changes.write,
            changes_files=True,
        ),
    ]
}


@dataclass(frozen=True)
class BashTool:
    """The built-in `bash`, for an extension that registers a `bash` of its own.

    What it has goes to `register_tool`, as it is or changed. Each one is a copy.
    """

    description: str
    parameters: dict[str, Any]
    prompt_snippet: str
    execute: Callable[[dict[str, object], ToolContext], Awaitable[ToolOutput]]
    """Run the `command` of the arguments, in `ctx.cwd` and until `ctx.signal` is set.

    It raises an exception if the command fails, whose text is what the model should get.
    """


def create_bash_tool() -> BashTool:
    """The `bash` of ppi itself, also if an extension has replaced it. As in pi, no
    `tool_call` handler sees what an extension runs with it."""
    tool = TOOLS["bash"]
    return BashTool(
        tool.declaration["description"],
        json_copy(tool.declaration["parameters"]),
        tool.snippet,
        cast(Callable[..., Awaitable[ToolOutput]], tool.function),
    )
