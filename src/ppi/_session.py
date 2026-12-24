import asyncio
import logging
import os
import time
from collections.abc import Callable, Sequence
from contextlib import aclosing
from pathlib import Path
from typing import Self

import httpx

from ppi import _anthropic, _tools
from ppi._contract import (
    ExtensionContext,
    RegisteredTool,
    ToolContext,
    ToolError,
    to_result,
)
from ppi._extensions import Extension, ExtensionHost
from ppi._session_file import SessionFile
from ppi._signal import CancelSignal
from ppi._types import (
    AgentEvent,
    AssistantMessage,
    ExtensionError,
    Message,
    PpiError,
    SessionBusyError,
    SessionClosedError,
    SystemMessage,
    Tool,
    ToolCall,
    ToolExecutionEnd,
    ToolExecutionStart,
    ToolExecutionUpdate,
    ToolResult,
    ToolResultEvent,
    ToolResultMessage,
    UserMessage,
)

type Listener = Callable[[AgentEvent], None]


def _log_error(error: ExtensionError) -> None:
    logging.getLogger("ppi").error("%s", error, exc_info=error.__cause__)


async def create_agent_session(
    *,
    model: str = "claude-opus-5-6",
    persist: bool = True,
    extensions: Sequence[Extension | str | os.PathLike[str]] = (),
    on_extension_error: Callable[[ExtensionError], None] = _log_error,
) -> "AgentSession":
    """Create a session, saved under `~/.ppi/sessions` from the first prompt on.

    With `persist=False` it is kept in memory only. Nothing is discovered or trusted
    unless you ask for it.

    An extension is a function that takes the ExtensionAPI, or the path of a Python file
    that defines one named `extension`. They load in the given order. One that fails is
    left out, and the session works without it. `on_extension_error` is told about that,
    and about every later failure. If it raises, creating the session or the prompt fails
    with that exception. By default the error is logged.
    """
    try:
        cwd = os.getcwd()
    except FileNotFoundError:
        raise PpiError(
            "The current directory no longer exists. Change to another one."
        ) from None
    host = ExtensionHost(on_extension_error)
    for extension in extensions:
        await host.load(extension)
    return AgentSession(model, cwd, SessionFile(cwd) if persist else None, host)


class AgentSession:
    """One conversation. Get one from `create_agent_session`, and close it after use."""

    def __init__(
        self,
        model: str,
        cwd: str,
        file: SessionFile | None,
        extensions: ExtensionHost,
    ) -> None:
        self._model = model
        self._cwd = cwd
        self._file = file
        if file:
            file.append("model_change", save=False, provider="anthropic", modelId=model)
            # shortcut: requests leave the level out, and "medium" is what the default
            # model then uses, but not every older one. Record the level that is sent
            # when it can be chosen (ticket 21).
            file.append("thinking_level_change", save=False, thinkingLevel="medium")
        self._extensions = extensions
        self._tools: dict[str, RegisteredTool] = {}
        self._signal = CancelSignal()
        self._messages: list[Message] = []
        self._listeners: list[Listener] = []
        self._run: asyncio.Task[None] | None = None
        self._closed = False
        # A model may think for minutes without sending anything.
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(600, connect=10))

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    @property
    def messages(self) -> list[Message]:
        return list(self._messages)

    @property
    def session_file(self) -> Path | None:
        """Where the session is saved, or None if it is not.

        The file exists once the first prompt has been sent.
        """
        return self._file.path if self._file else None

    @property
    def last_assistant_text(self) -> str | None:
        """The text of the latest answer, or None if there is no answer yet."""
        for message in reversed(self._messages):
            if message["role"] == "assistant":
                return "".join(
                    block["text"]
                    for block in message["content"]
                    if block["type"] == "text"
                )
        return None

    def subscribe(self, listener: Listener) -> Callable[[], None]:
        """Call `listener` with every event, and return a function that stops it.

        An exception in a listener ends the prompt and is raised from it.
        """
        self._listeners.append(listener)

        def unsubscribe() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return unsubscribe

    async def prompt(self, text: str) -> None:
        """Send a message and return once the agent has settled.

        As in pi, a provider failure is not raised: the last message then has the
        stopReason "error" and an errorMessage. A message that cannot be saved raises
        SessionFileError, and is then not part of the conversation.
        """
        if self._closed:
            raise SessionClosedError(
                "This session is closed. Create a new one to send a prompt."
            )
        if self._run:
            raise SessionBusyError(
                "The session is still answering another prompt. Wait for that one first."
            )
        key = _anthropic.api_key()
        self._signal = CancelSignal()
        # Its own task, so that close() can stop the run without cancelling the caller.
        self._run = asyncio.create_task(self._answer(text, key))
        try:
            await self._run
        except asyncio.CancelledError:
            self._signal.set()
            caller = asyncio.current_task()
            if self._closed and not (caller and caller.cancelling()):
                raise SessionClosedError(
                    "The session was closed during the prompt."
                ) from None
            raise
        finally:
            self._run = None

    async def close(self) -> None:
        """Stop a running prompt and release the connections. Safe to repeat."""
        self._closed = True
        if self._run:
            self._run.cancel()
            await asyncio.wait([self._run])
        await self._client.aclose()

    def _emit(self, event: AgentEvent) -> None:
        for listener in list(self._listeners):
            listener(event)

    def _record(self, message: Message) -> None:
        """Save a message, and only then tell the subscribers, who may fail."""
        if self._file:
            # The file starts with the first user message, as in pi.
            save = message["role"] != "system" or bool(self._messages)
            self._file.append("message", save=save, message=message)
        self._messages.append(message)
        self._emit({"type": "message_end", "message": message})

    async def _answer(self, text: str, key: str) -> None:
        start = len(self._messages)
        user: UserMessage = {
            "role": "user",
            "content": [{"type": "text", "text": text}],
            "timestamp": time.time_ns() // 1_000_000,
        }
        self._emit({"type": "agent_start"})
        self._emit({"type": "turn_start"})
        self._declare_tools()
        self._emit({"type": "message_start", "message": user})
        self._record(user)
        while True:
            messages = _with_one_system_message(
                _tools.with_missing_results(self._messages)
            )
            stream = _anthropic.stream(self._client, key, self._model, messages)
            async with aclosing(stream):
                async for event in stream:
                    if event["type"] == "message_end":
                        self._record(event["message"])
                    else:
                        self._emit(event)
            answer = self._messages[-1]
            results: list[ToolResultMessage] = []
            if answer["role"] == "assistant" and answer["stopReason"] != "error":
                results = await self._run_tools(answer)
            self._emit({"type": "turn_end", "message": answer, "toolResults": results})
            if not results:
                break
            self._emit({"type": "turn_start"})
            self._declare_tools()
        self._emit({"type": "agent_end", "messages": self._messages[start:]})
        self._emit({"type": "agent_settled"})

    def _declare_tools(self) -> None:
        """Tell the model which tools and prompt text are new since the last request."""
        self._tools = {**_tools.TOOLS, **self._extensions.tools()}
        now = _current_system_message(self._messages)
        before = {tool["name"]: tool for tool in now.get("toolsAdded", [])}
        added = [
            tool.declaration
            for name, tool in self._tools.items()
            if before.get(name) != tool.declaration
        ]
        sections = {
            name: section
            for name, section in _prompt_sections(self._cwd, self._tools).items()
            if now["sections"].get(name) != section
        }
        if not added and not sections:
            return
        system: SystemMessage = {
            "role": "system",
            "content": "",
            "sections": sections,
            "timestamp": time.time_ns() // 1_000_000,
        }
        if added:
            system["toolsAdded"] = added
        if replaced := [tool["name"] for tool in added if tool["name"] in before]:
            system["toolsRemoved"] = [{"name": name} for name in replaced]
        self._emit({"type": "message_start", "message": system})
        self._record(system)

    async def _notify(
        self, event: ToolExecutionStart | ToolExecutionUpdate | ToolExecutionEnd
    ) -> None:
        """Tell the extensions and then, as in pi, the subscribers."""
        await self._extensions.notify(event, self._context())
        self._emit(event)

    def _context(self) -> ExtensionContext:
        return ExtensionContext(self._cwd, self._signal)

    async def _run_tools(self, answer: AssistantMessage) -> list[ToolResultMessage]:
        calls = [block for block in answer["content"] if block["type"] == "toolCall"]
        # As in pi, one sequential tool makes all calls of the reply run in order.
        in_order = any(
            call["name"] in self._tools and self._tools[call["name"]].sequential
            for call in calls
        )
        results: list[ToolResultMessage] = []
        for batch in [[call] for call in calls] if in_order else [calls]:
            results += await self._run_batch(batch, answer["stopReason"] == "length")
        return results

    async def _run_batch(
        self, calls: list[ToolCall], truncated: bool
    ) -> list[ToolResultMessage]:
        """Check the calls in order, run them together, record results in that order."""
        results: dict[int, ToolResultMessage] = {}
        ready: list[tuple[int, RegisteredTool, dict[str, object]]] = []

        async def finish(
            index: int,
            result: ToolResult,
            *,
            is_error: bool,
            duration: int | None = None,
        ) -> None:
            call = calls[index]
            end: ToolExecutionEnd = {
                "type": "tool_execution_end",
                "toolCallId": call["id"],
                "toolName": call["name"],
                "result": result,
                "isError": is_error,
            }
            if duration is not None:
                end["durationMs"] = duration
            await self._notify(end)
            message: ToolResultMessage = {
                "role": "toolResult",
                "toolCallId": call["id"],
                "toolName": call["name"],
                **result,
                "isError": is_error,
                "timestamp": time.time_ns() // 1_000_000,
            }
            if duration is not None:
                message["durationMs"] = duration
            results[index] = message

        async def run(
            index: int, tool: RegisteredTool, arguments: dict[str, object]
        ) -> None:
            call = calls[index]
            loop = asyncio.get_running_loop()
            updates: asyncio.Queue[ToolExecutionUpdate | None] = asyncio.Queue()

            def progress(partial: str | ToolResult) -> None:
                update: ToolExecutionUpdate = {
                    "type": "tool_execution_update",
                    "toolCallId": call["id"],
                    "toolName": call["name"],
                    "args": call["arguments"],
                    "partialResult": to_result(partial),
                }
                # Tools that are not async call this from their own thread.
                loop.call_soon_threadsafe(updates.put_nowait, update)

            async def publish() -> None:
                while update := await updates.get():
                    await self._notify(update)

            ctx = ToolContext(self._cwd, self._signal, call["id"], progress)
            async with asyncio.TaskGroup() as group:
                group.create_task(publish())
                result: ToolResult
                started = time.perf_counter()
                is_error = False
                try:
                    result = await tool.run(arguments, ctx)
                except ToolError as error:
                    result, is_error = to_result(str(error)), True
                except asyncio.CancelledError:
                    # Now, because a thread cannot be cancelled in any other way.
                    self._signal.set()
                    raise
                duration = round((time.perf_counter() - started) * 1000)
                # Comes after every update that the tool has sent. Later ones are ignored.
                loop.call_soon(updates.put_nowait, None)
            event: ToolResultEvent = {
                "type": "tool_result",
                "toolCallId": call["id"],
                "toolName": call["name"],
                "input": arguments,
                **result,
                "isError": is_error,
            }
            event = await self._extensions.after_call(event, self._context())
            result = {"content": event["content"]}
            if "details" in event:
                result["details"] = event["details"]
            if "usage" in event:
                result["usage"] = event["usage"]
            await finish(index, result, is_error=event["isError"], duration=duration)

        for index, call in enumerate(calls):
            name = call["name"]
            await self._notify(
                {
                    "type": "tool_execution_start",
                    "toolCallId": call["id"],
                    "toolName": name,
                    "args": call["arguments"],
                }
            )
            try:
                if truncated:
                    raise ToolError(
                        f'Tool call "{name}" was not executed: the response hit '
                        "the output token limit, so its arguments may be truncated. "
                        "Re-issue the tool call with complete arguments."
                    )
                if not (tool := self._tools.get(name)):
                    available = ", ".join(self._tools)
                    raise ToolError(
                        f"Tool {name} not found. Available tools: {available}"
                    )
                if "argumentsError" in call:
                    raise ToolError(
                        f'Invalid arguments for tool "{name}": {call["argumentsError"]}'
                    )
                arguments = await self._extensions.before_call(
                    tool,
                    call["id"],
                    tool.check(call["arguments"]),
                    self._context(),
                )
            except ToolError as error:
                await finish(index, to_result(str(error)), is_error=True)
            else:
                ready.append((index, tool, arguments))
        try:
            async with asyncio.TaskGroup() as group:
                for item in ready:
                    group.create_task(run(*item))
        except BaseExceptionGroup as failed:
            # Only the application's own code can fail here, such as a subscriber, and its
            # exception is what we promise.
            error: BaseException = failed
            while isinstance(error, BaseExceptionGroup):
                error = error.exceptions[0]
            raise error from error.__cause__
        ordered = [results[index] for index in range(len(calls))]
        for result in ordered:
            self._emit({"type": "message_start", "message": result})
            self._record(result)
        return ordered


def _current_system_message(messages: list[Message]) -> SystemMessage:
    """What all system messages together say, as pi replays them."""
    sections: dict[str, str] = {}
    tools: dict[str, Tool] = {}
    timestamp = 0
    for message in messages:
        if message["role"] == "system":
            timestamp = timestamp or message["timestamp"]
            sections |= message["sections"]
            for removed in message.get("toolsRemoved", []):
                tools.pop(removed["name"], None)
            for tool in message.get("toolsAdded", []):
                tools[tool["name"]] = tool
    return {
        "role": "system",
        "content": "",
        "sections": sections,
        "toolsAdded": list(tools.values()),
        "timestamp": timestamp,
    }


def _with_one_system_message(messages: list[Message]) -> list[Message]:
    others = [message for message in messages if message["role"] != "system"]
    return [_current_system_message(messages), *others]


def _prompt_sections(cwd: str, tools: dict[str, RegisteredTool]) -> dict[str, str]:
    snippets = [
        f"- {name}: {tool.snippet}" for name, tool in tools.items() if tool.snippet
    ]
    rules = [
        "Use bash for file operations like ls, rg, find",
        *(rule for tool in tools.values() for rule in tool.guidelines),
        "Be concise in your responses",
        "Show file paths clearly when working with files",
    ]
    # In order, and each one once.
    listed = "\n".join(f"- {rule}" for rule in dict.fromkeys(rules) if rule)
    return {
        "preamble": "You are a coding assistant running inside ppi, a coding agent "
        "harness. Help users inspect files, run commands, and modify code.",
        "tools": "<tools>\n" + "\n".join(snippets) + "\n\nAdditional tools may be "
        "available.\n</tools>",
        "rules": f"<rules>\n{listed}\n</rules>",
        "cwd": f"<cwd>\n{cwd}\n</cwd>",
    }
