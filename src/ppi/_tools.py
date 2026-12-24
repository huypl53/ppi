"""The built-in tools, independent of the model provider and of the agent loop."""

import asyncio
import codecs
import json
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
from dataclasses import dataclass
from typing import Any, BinaryIO

from ppi import _changes
from ppi._signal import CancelSignal
from ppi._types import Message, Tool, ToolCall

MAX_LINES = 2000
MAX_BYTES = 50 * 1024
MAX_TIMEOUT = 2_147_483.647
"""In seconds, the same as in pi."""

CHANGES = ("edit", "write")
"""The tools that get more time, so that nothing changes once the prompt has ended."""

HUNG_CHANGE = (
    "The change had begun, but did not finish in time after the abort. It may still take "
    "effect: read the file before you go on."
)

IDLE_SECONDS = 0.1
"""How long the output must be silent, once the shell has exited, to count as over."""


class ToolError(Exception):
    """A failure whose message is the tool's result."""


@dataclass(frozen=True)
class _BuiltinTool:
    declaration: Tool
    snippet: str
    run: Callable[..., Awaitable[str]]


def check_arguments(call: ToolCall) -> dict[str, object]:
    """The arguments to run the call with. Raises ToolError if it cannot run."""
    name = call["name"]
    if name not in TOOLS:
        raise ToolError(f"Tool {name} not found. Available tools: {', '.join(TOOLS)}")
    if "argumentsError" in call:
        raise ToolError(
            f'Invalid arguments for tool "{name}": {call["argumentsError"]}'
        )
    # shortcut: knows only the strings, numbers and lists of the built-in tools, replace
    # it with a schema validator when extensions bring their own (issue #7).
    parameters = TOOLS[name].declaration["parameters"]
    arguments: dict[str, object] = {}
    errors: list[str] = []
    for key, schema in parameters["properties"].items():
        value = call["arguments"].get(key)
        if schema["type"] in ("number", "array") and isinstance(value, str):
            # As in pi, because models often send "5" for 5.
            with suppress(ValueError, RecursionError):
                value = json.loads(value)
        if schema["type"] == "array" and isinstance(value, dict):
            # Also as in pi, for models that send a single item without its list.
            value = [value]
        if value is None:
            if key in parameters["required"]:
                errors.append(f"  - {key}: is required")
        elif schema["type"] == "string" and not isinstance(value, str):
            errors.append(f"  - {key}: must be a string")
        elif schema["type"] == "number" and (
            isinstance(value, bool) or not isinstance(value, int | float)
        ):
            errors.append(f"  - {key}: must be a number")
        elif schema["type"] == "array" and (wrong := _wrong_items(key, value, schema)):
            errors += wrong
        else:
            arguments[key] = value
    if errors:
        raise ToolError(
            f'Validation failed for tool "{name}":\n'
            + "\n".join(errors)
            + f"\n\nReceived arguments:\n{json.dumps(call['arguments'])}"
        )
    return arguments


def _wrong_items(key: str, items: object, schema: dict[str, Any]) -> list[str]:
    if not isinstance(items, list):
        return [f"  - {key}: must be an array"]
    errors: list[str] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            errors.append(f"  - {key}.{index}: must be an object")
            continue
        errors += [
            f"  - {key}.{index}.{name}: must be a string"
            for name in schema["items"]["required"]
            if not isinstance(item.get(name), str)
        ]
    return errors


async def run_tool(
    name: str, arguments: dict[str, object], cwd: str, signal: CancelSignal
) -> str:
    """Raises ToolError with what to tell the model if the tool fails."""
    try:
        return await TOOLS[name].run(cwd, signal, **arguments)
    except ToolError:
        raise
    # Whatever goes wrong in a tool is for the model to read and work around.
    except Exception as error:  # noqa: BLE001
        raise ToolError(str(error) or type(error).__name__) from error


def with_missing_results(messages: list[Message]) -> list[Message]:
    """The conversation as providers accept it, with a result for every call.

    A call has none if its prompt ended before the tools did, as in a crash. As in pi,
    a failed or aborted answer is left out, and so are its calls, which never ran.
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
            waiting.pop(message["toolCallId"], None)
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
    loop = asyncio.get_running_loop()
    output = _Output()
    ended = asyncio.Event()
    exited = asyncio.Event()
    # Our own pipe, because on some Python versions a process with asyncio's pipes does
    # not count as finished while a background process still holds them.
    read_end, write_end = os.pipe()

    def receive() -> None:
        if data := os.read(read_end, 1 << 16):
            output.add(data)
        else:
            loop.remove_reader(read_end)
            ended.set()

    def reap() -> None:
        process.wait()
        # The event loop is gone if it did not wait for us.
        with suppress(RuntimeError):
            loop.call_soon_threadsafe(exited.set)

    async def finish() -> None:
        await exited.wait()
        size = -1
        while not ended.is_set() and size != output.size:
            size = output.size
            await _wait(ended)

    shell = shutil.which("/bin/bash") or shutil.which("bash") or "sh"
    try:
        # Not asyncio's way to start it, which loses the process if it is cancelled.
        process = subprocess.Popen(  # noqa: ASYNC220
            [shell, "-c", command],
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=write_end,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except BaseException:
        os.close(read_end)
        raise
    finally:
        os.close(write_end)
    threading.Thread(target=reap, daemon=True).start()
    loop.add_reader(read_end, receive)
    finishing = asyncio.create_task(finish())
    tasks = [finishing, asyncio.create_task(signal.wait())]
    finished = False
    aborted = False
    try:
        try:
            await asyncio.wait(
                tasks, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
            )
            finished = finishing.done()
            aborted = not finished and signal.cancelled
        except asyncio.CancelledError:
            # The event loop is shutting down, which ends every task at once.
            aborted = True
        finally:
            for task in tasks:
                task.cancel()
            status = process.returncode
            # As in pi, a command that ends by itself leaves its background processes
            # running, for later commands to use.
            alive = not finished and _kill_group(process.pid)
            await exited.wait()
            # Again, because macOS misses a process that is just being forked. Bounded,
            # because nothing can end a process that hangs in the kernel.
            for _ in range(100):
                if not alive:
                    break
                await asyncio.sleep(0.01)
                alive = _kill_group(process.pid)
            if not finished:
                await _wait(ended)
    except asyncio.CancelledError:
        # Given up while cleaning up, so nobody will read the result that names the file.
        output.close()
        output.delete()
        raise
    finally:
        loop.remove_reader(read_end)
        os.close(read_end)
        output.close()

    text = output.text()
    if aborted:
        raise ToolError(f"{text}\n\nCommand aborted" if text else "Command aborted")
    if not finished:
        timed_out = f"Command timed out after {timeout} seconds"
        if status is not None:
            timed_out += (
                f". The shell itself exited with code {status}, but processes it left "
                "in the background kept writing output."
            )
        raise ToolError(f"{text}\n\n{timed_out}" if text else timed_out)
    text = text or "(no output)"
    if status:
        # A shell that a signal ended counts as 128 and the signal, as shells do it.
        code = status if status > 0 else 128 - status
        raise ToolError(f"{text}\n\nCommand exited with code {code}")
    return text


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

    def __init__(self) -> None:
        self.size = 0
        self._newlines = 0
        self._end = b""
        self._unsaved = b""
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._file: BinaryIO | None = None
        self._saved = ""

    def add(self, data: bytes, *, final: bool = False) -> None:
        # What the model sees is always valid text, and the saved copy is what came.
        text = self._decoder.decode(data, final).encode()
        self.size += len(text)
        self._newlines += text.count(b"\n")
        self._end = (self._end + text)[-2 * MAX_BYTES :]
        if not self._saved:
            self._unsaved += data
        if self._file:
            self._save(data)
        elif not self._saved and self._is_long():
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
        return f"{text}\n\n[Showing {showing} {self._saved}]"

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
        if self._file:
            self._file.close()
            self._file = None
            with suppress(OSError):
                os.unlink(self._saved.removeprefix("Full output: "))

    def _fail(self, error: OSError) -> None:
        self._saved = f"Could not save the full output: {error.strerror or error}"


def _size(count: int) -> str:
    if count < 1024 * 1024:
        return f"{count / 1024:.1f}KB"
    return f"{count / 1024 / 1024:.1f}MB"


TOOLS = {
    tool.declaration["name"]: tool
    for tool in [
        _BuiltinTool(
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
            run=_read,
        ),
        _BuiltinTool(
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
        _BuiltinTool(
            declaration=_changes.EDIT,
            snippet="Make precise file edits with exact text replacement, including "
            "multiple disjoint edits in one call",
            run=_changes.edit,
        ),
        _BuiltinTool(
            declaration=_changes.WRITE,
            snippet="Create or overwrite files",
            run=_changes.write,
        ),
    ]
}
