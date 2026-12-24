import asyncio
import logging
import math
import os
import re
import time
from collections.abc import Callable, Coroutine, Generator, Mapping, Sequence
from contextlib import aclosing, contextmanager, suppress
from pathlib import Path
from typing import Any, Literal, Self

import httpx

from ppi import _anthropic, _changes, _openai, _responses, _tools
from ppi._context import (
    Restored,
    restore,
    system_change,
    with_one_system_message,
    with_user_first,
)
from ppi._contract import (
    ExtensionContext,
    RegisteredTool,
    ToolContext,
    ToolError,
    to_result,
)
from ppi._extensions import Extension, ExtensionHost
from ppi._http import api_key
from ppi._models import Model, Models, for_model, total_usage, with_unique_ids
from ppi._session_file import SessionFile, current_directory
from ppi._signal import CancelSignal
from ppi._types import (
    AgentEvent,
    AssistantMessage,
    ExtensionError,
    Message,
    ModelNotFoundError,
    PpiError,
    QueuedMessages,
    SessionBusyError,
    SessionClosedError,
    SystemMessage,
    ToolCall,
    ToolExecutionEnd,
    ToolExecutionStart,
    ToolExecutionUpdate,
    ToolResult,
    ToolResultEvent,
    ToolResultMessage,
    Usage,
    UserMessage,
)

PROVIDERS = {
    "anthropic-messages": _anthropic,
    "openai-completions": _openai,
    "openai-responses": _responses,
}

type Listener = Callable[[AgentEvent], None]
type _ToolExecutionEvent = ToolExecutionStart | ToolExecutionUpdate | ToolExecutionEnd

GRACE_SECONDS = 2.0
"""How long tools may take to clean up and return once the run is cancelled."""

HURRY_SECONDS = 0.1
"""How long they get when the prompt is cancelled a second time."""

CHANGE_SECONDS = 5.0
"""How much longer a change to a file may take that has begun and cannot be stopped."""


def _log_error(error: ExtensionError) -> None:
    logging.getLogger("ppi").error("%s", error, exc_info=error.__cause__)


async def create_agent_session(
    *,
    model: str | None = None,
    settings: Mapping[str, object] | None = None,
    persist: bool = True,
    session_file: str | os.PathLike[str] | None = None,
    extensions: Sequence[Extension | str | os.PathLike[str]] = (),
    on_extension_error: Callable[[ExtensionError], None] = _log_error,
) -> "AgentSession":
    """Create a session, saved under `~/.ppi/sessions` from the first prompt on.

    With `persist=False` it is kept in memory only. `model` is written `provider/id`, or
    as the ID alone if it is a known one, and overrides the default in `settings`.
    Nothing is discovered or trusted unless you ask for it: pass `load_settings()` to
    use the settings file of the user.

    With `session_file` the session continues the one in that file, in the directory and
    with the model of that session. `list_sessions`, `fork_session` and `import_session`
    give such files. Until it is closed, nobody else can continue the same file.
    An extension is a function that takes the ExtensionAPI, or the path of a Python file
    that defines one named `extension`. They load in the given order. One that fails is
    left out, and the session works without it. `on_extension_error` is told about that,
    and about every later failure. If it raises, creating the session or the prompt fails
    with that exception. By default the error is logged.
    """
    models = Models(settings or {})
    chosen = None if model is None else models.find(model)
    if session_file is None:
        chosen = chosen or models.default()
        cwd = current_directory()
        host = await _load(extensions, on_extension_error)
        file = SessionFile.new(cwd) if persist else None
        return AgentSession(chosen, models, cwd, file, host)
    if not persist:
        raise PpiError("A session that continues a file is saved: use persist=True.")
    file, entries, branch = SessionFile.open(session_file)
    try:
        restored = restore(entries, branch)
        if not chosen and restored.model:
            try:
                chosen = models.find(restored.model)
            except ModelNotFoundError as error:
                raise ModelNotFoundError(
                    f"The session cannot go on with its own model. {error} Or choose "
                    "another model for the session: use --model, or model= in the SDK."
                ) from None
        chosen = chosen or models.default()
        host = await _load(extensions, on_extension_error)
        return AgentSession(chosen, models, file.cwd, file, host, restored)
    except BaseException:
        file.close()
        raise


async def _load(
    extensions: Sequence[Extension | str | os.PathLike[str]],
    report: Callable[[ExtensionError], None],
) -> ExtensionHost:
    host = ExtensionHost(report)
    for extension in extensions:
        await host.load(extension)
    return host


class AgentSession:
    """One conversation. Get one from `create_agent_session`, and close it after use."""

    def __init__(
        self,
        model: Model,
        models: Models,
        cwd: str,
        file: SessionFile | None,
        extensions: ExtensionHost,
        restored: Restored | None = None,
    ) -> None:
        restored = restored or Restored()
        self._model = model
        self._models = models
        self._key = ""
        self._cwd = cwd
        self._file = file
        if file and restored.model != f"{model.provider}/{model.id}":
            file.append(
                "model_change",
                save=False,
                provider=model.provider,
                modelId=model.id,
            )
        if file and restored.thinking_level != "medium":
            # shortcut: requests leave the level out, and "medium" is what the default
            # model then uses, but not every other one. Record the level that is sent
            # when it can be chosen (ticket 21).
            file.append("thinking_level_change", save=False, thinkingLevel="medium")
        self._extensions = extensions
        self._tools: dict[str, RegisteredTool] = {}
        self._messages = restored.messages
        self._usage = restored.usage
        self._name = restored.name
        self._steering: list[UserMessage] = []
        self._follow_up: list[UserMessage] = []
        self._listeners: list[Listener] = []
        self._run: asyncio.Task[None] | None = None
        self._signal = CancelSignal()
        self._hurry = False
        self._closed = False
        # A model may think for minutes without sending anything.
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(600, connect=10))

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    @property
    def model(self) -> Model:
        """The model that the next turn uses.

        If its `cost` is None, its prices are not known and zero is recorded. Warn your
        users about that, also after `set_model`.
        """
        return self._model

    @property
    def usage(self) -> Usage:
        """Tokens and cost of the whole session, in USD, with all that its file holds."""
        return total_usage([self._usage])

    @property
    def name(self) -> str | None:
        """What the user calls the session."""
        return self._name

    def set_name(self, name: str) -> None:
        """Name the session, to find it later. An empty name takes the name away.

        In a new session, the name is saved together with the first message.
        """
        if self._closed:
            raise SessionClosedError(
                "This session is closed. Open it again to give it a name."
            )
        name = re.sub(r"[\r\n]+", " ", name).strip()
        if self._file:
            self._file.append("session_info", save=self._file.exists, name=name)
        self._name = name or None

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
    def lost_lines(self) -> int:
        """How many lines at the end of the file could not be read when it was opened.

        They stay in the file, but the conversation goes on without them, so warn your
        users. Half a line at the very end is not counted: a crash can leave one.
        """
        return self._file.lost_lines if self._file else 0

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

    async def prompt(
        self,
        text: str,
        *,
        streaming_behavior: Literal["steer", "followUp"] | None = None,
    ) -> None:
        """Send a message and return once the agent has settled.

        If it is still working, this raises SessionBusyError, unless `streaming_behavior`
        says how to queue the message: then it does that and returns at once.

        As in pi, a provider failure is not raised: the last message then has the
        stopReason "error" and an errorMessage. A message that cannot be saved raises
        SessionFileError, and is then not part of the conversation.

        Cancelling the task that awaits this stops the run like `abort()`, and only then
        raises CancelledError. Cancelling it again cuts the time for tools short.
        """
        if self._closed:
            raise SessionClosedError(
                "This session is closed. Create a new one to send a prompt."
            )
        if self._run and not self._run.done():
            if not streaming_behavior:
                raise SessionBusyError(
                    "The session is still answering another prompt. Wait for that one "
                    "first, or pass streaming_behavior to queue this one."
                )
            self._enqueue(text, streaming_behavior)
            return
        self._key = _key(self._model)
        signal = self._signal = CancelSignal()
        self._hurry = False
        # Its own task, so that the run can record how it ended before the caller goes on.
        run = self._run = asyncio.create_task(self._answer(text, signal))
        cancelled = None
        while not run.done():
            try:
                await asyncio.wait([run])
            except asyncio.CancelledError as error:
                if cancelled:
                    self._hurry = True
                    run.cancel()
                cancelled = error
                self._stop()
        failure = None if run.cancelled() else run.exception()
        if cancelled:
            raise cancelled from failure
        if failure:
            raise failure
        if self._closed and signal.cancelled:
            raise SessionClosedError("The session was closed during the prompt.")

    async def steer(self, text: str) -> None:
        """Queue a message that the model gets before its next answer.

        That is after the tools of the current one have run. As in pi, it gets one such
        message at a time. If no prompt runs, the message is sent along with the next one.
        """
        self._enqueue(text, "steer")

    async def follow_up(self, text: str) -> None:
        """Queue a message that is sent once the agent would otherwise stop.

        Messages from `steer` go first. If no prompt runs, it waits for the next one.
        """
        self._enqueue(text, "followUp")

    def get_steering_messages(self) -> list[str]:
        """The messages from `steer` that have not been sent yet."""
        return [_text(message) for message in self._steering]

    def get_follow_up_messages(self) -> list[str]:
        """The messages from `follow_up` that have not been sent yet."""
        return [_text(message) for message in self._follow_up]

    def clear_queue(self) -> QueuedMessages:
        """Drop the messages that have not been sent yet, and return them.

        A user interface can give them back to the user, for example before it aborts.
        """
        cleared: QueuedMessages = {
            "steering": self.get_steering_messages(),
            "followUp": self.get_follow_up_messages(),
        }
        self._steering.clear()
        self._follow_up.clear()
        self._emit_queue()
        return cleared

    async def abort(self) -> None:
        """Stop a running prompt, and return once the agent has settled.

        Tools get two seconds to clean up and return, and a change to a file that has
        begun gets five more. As in pi, the prompt then returns normally, and the last
        message has the stopReason "aborted".

        As in pi, queued messages stay queued and are sent with the next prompt. Call
        `clear_queue()` first if the user should decide about them. Closing drops them.

        Do not await this in a tool or a handler: it would wait for itself.
        """
        self._stop()
        if self._run:
            await asyncio.wait([self._run])

    def set_model(self, name: str) -> None:
        """Switch to another model, named as in `create_agent_session`.

        As in pi, this is recorded at once, and a running prompt uses the new model from
        its next turn on.
        """
        if self._closed:
            raise SessionClosedError(
                "This session is closed. Create a new one to choose a model."
            )
        model = self._models.find(name)
        key = _key(model)
        if self._file:
            self._file.append(
                "model_change",
                # The file starts with the first user message.
                save=any(message["role"] == "user" for message in self._messages),
                provider=model.provider,
                modelId=model.id,
            )
        self._model, self._key = model, key

    async def close(self) -> None:
        """Stop a running prompt and release the connections. Safe to repeat.

        Do not await this in a tool or a handler: it would wait for itself.
        """
        self._closed = True
        await self.abort()
        if self._file:
            self._file.close()
        await self._client.aclose()

    def _stop(self) -> None:
        if self._run and not self._run.done() and not self._signal.cancelled:
            self._signal._set()
            # Not at once, because a run that has not started yet would never record
            # the user's message.
            asyncio.get_running_loop().call_soon(self._run.cancel)

    def _emit(self, event: AgentEvent) -> None:
        for listener in list(self._listeners):
            listener(event)

    def _emit_queue(self) -> None:
        self._emit(
            {
                "type": "queue_update",
                "steering": self.get_steering_messages(),
                "followUp": self.get_follow_up_messages(),
            }
        )

    def _enqueue(self, text: str, behavior: Literal["steer", "followUp"]) -> None:
        if self._closed:
            raise SessionClosedError(
                "This session is closed. Create a new one to send a message."
            )
        queue = self._steering if behavior == "steer" else self._follow_up
        queue.append(_user_message(text))
        self._emit_queue()

    def _next_queued(self, queue: list[UserMessage]) -> list[UserMessage]:
        """Take the first message out, because as in pi each one gets its own turn."""
        if not queue:
            return []
        message = queue.pop(0)
        self._emit_queue()
        return [message]

    def _record(self, message: Message) -> None:
        """Save a message, and only then tell the subscribers, who may fail."""
        if self._file:
            # The file starts with the first user message, as in pi.
            save = message["role"] != "system" or bool(self._messages)
            self._file.append("message", save=save, message=message)
        self._messages.append(message)
        if message["role"] == "assistant" or message["role"] == "toolResult":
            # As in pi, what a tool spent on model calls counts too.
            if usage := message.get("usage"):
                self._usage = total_usage([self._usage, usage])
        self._emit({"type": "message_end", "message": message})

    async def _answer(self, text: str, signal: CancelSignal) -> None:
        queued = [_user_message(text), *self._next_queued(self._steering)]
        aborted = False
        # As in pi, what is queued goes on after an error, but not after an abort.
        while queued and not aborted:
            aborted = await self._run_agent(queued, signal)
            if not aborted:
                queued = self._next_queued(self._steering)
                queued = queued or self._next_queued(self._follow_up)
        self._emit({"type": "agent_settled", "aborted": aborted})

    async def _run_agent(
        self, messages: list[UserMessage], signal: CancelSignal
    ) -> bool:
        """Work until there is nothing left to do. Returns whether it was aborted."""
        start = len(self._messages)
        self._emit({"type": "agent_start"})
        while True:
            self._emit({"type": "turn_start"})
            if messages or not signal.cancelled:
                self._declare_tools()
            for message in messages:
                self._emit({"type": "message_start", "message": message})
                self._record(message)
            if signal.cancelled and (run := asyncio.current_task()):
                # As in pi, a run that ends during its tools ends with an empty answer.
                # The provider gives up at its first wait, before it sends anything.
                run.cancel()
            # Read together, so that no other provider gets the key after a switch.
            model, key = self._model, self._key
            provider = PROVIDERS[model.api]
            context = with_one_system_message(self._messages)
            context = with_user_first(_tools.with_missing_results(context))
            context = for_model(context, model)
            stream = provider.stream(self._client, key, model, context)
            async with aclosing(stream):
                async for event in stream:
                    if event["type"] == "message_end":
                        self._record(with_unique_ids(event["message"], self._messages))
                    else:
                        self._emit(event)
            answer = self._messages[-1]
            results: list[ToolResultMessage] = []
            assert answer["role"] == "assistant"
            failed = answer["stopReason"] in ("error", "aborted")
            if not failed:
                results = await self._run_tools(answer, signal)
            self._emit({"type": "turn_end", "message": answer, "toolResults": results})
            if failed:
                break
            messages = []
            if not signal.cancelled:
                messages = self._next_queued(self._steering)
                if not messages and not results:
                    messages = self._next_queued(self._follow_up)
            if not messages and not results:
                break
        self._emit({"type": "agent_end", "messages": self._messages[start:]})
        return signal.cancelled or answer["stopReason"] == "aborted"

    def _declare_tools(self) -> None:
        """Tell the model what became of the tools and the prompt since the last request."""
        self._tools = {**_tools.TOOLS, **self._extensions.tools()}
        wanted: SystemMessage = {
            "role": "system",
            "content": "",
            "sections": _prompt_sections(self._cwd, self._tools),
            "toolsAdded": [tool.declaration for tool in self._tools.values()],
            "timestamp": time.time_ns() // 1_000_000,
        }
        if change := system_change(self._messages, wanted):
            self._emit({"type": "message_start", "message": change})
            self._record(change)

    async def _run_tools(
        self, answer: AssistantMessage, signal: CancelSignal
    ) -> list[ToolResultMessage]:
        """Every call gets a result, also if the run is cancelled or a subscriber fails."""
        calls = [block for block in answer["content"] if block["type"] == "toolCall"]
        # As in pi, one sequential tool makes all calls of the reply run in order.
        in_order = any(
            call["name"] in self._tools and self._tools[call["name"]].sequential
            for call in calls
        )
        results: list[ToolResultMessage] = []
        supervisor = _Supervisor(signal, lambda: self._hurry)
        for batch in [[call] for call in calls] if in_order else [calls]:
            truncated = answer["stopReason"] == "length"
            for result in await self._run_batch(batch, truncated, supervisor):
                with supervisor.keep_going():
                    self._emit({"type": "message_start", "message": result})
                with supervisor.keep_going():
                    self._record(result)
                results.append(result)
        if supervisor.failures:
            raise supervisor.failures[0]
        return results

    async def _run_batch(
        self, calls: list[ToolCall], truncated: bool, supervisor: "_Supervisor"
    ) -> list[ToolResultMessage]:
        """Check the calls in order, run them together, return results in that order."""
        signal = supervisor.signal
        ctx = ExtensionContext(self._cwd, signal)
        results: dict[int, ToolResultMessage] = {}
        announced: set[int] = set()
        started: dict[int, float] = {}
        # What tools returned, in case the extensions do not finish with it.
        returned: dict[int, tuple[ToolResult, bool]] = {}
        ready: list[tuple[int, RegisteredTool, dict[str, object]]] = []

        # What subscribers must still get, by identity. A dictionary keeps the order.
        unsent: dict[int, _ToolExecutionEvent] = {}

        def send(event: _ToolExecutionEvent) -> None:
            if unsent.pop(id(event), None):
                self._emit(event)

        def tell(*events: _ToolExecutionEvent) -> Coroutine[None, None, None]:
            """Tell the extensions and then, as in pi, the subscribers.

            From this call on, subscribers get the events, whatever the extensions do.
            """
            unsent.update({id(event): event for event in events})

            async def work() -> None:
                for event in events:
                    try:
                        await self._extensions.notify(
                            event, ctx, lambda event=event: id(event) in unsent
                        )
                    finally:
                        send(event)

            return work()

        async def finish(*work: Coroutine[None, None, None]) -> None:
            await supervisor.finish(*work)
            # Handlers that still run are given up, and their events do not wait for them.
            for event in list(unsent.values()):
                with supervisor.keep_going():
                    send(event)

        def announce(index: int) -> ToolExecutionStart:
            announced.add(index)
            call = calls[index]
            return {
                "type": "tool_execution_start",
                "toolCallId": call["id"],
                "toolName": call["name"],
                "args": call["arguments"],
            }

        def conclude(
            index: int, result: ToolResult, is_error: bool
        ) -> ToolExecutionEnd:
            call = calls[index]
            end: ToolExecutionEnd = {
                "type": "tool_execution_end",
                "toolCallId": call["id"],
                "toolName": call["name"],
                "result": result,
                "isError": is_error,
            }
            message: ToolResultMessage = {
                "role": "toolResult",
                "toolCallId": call["id"],
                "toolName": call["name"],
                **result,
                "isError": is_error,
                "timestamp": time.time_ns() // 1_000_000,
            }
            if index in started:
                duration = round((time.perf_counter() - started[index]) * 1000)
                end["durationMs"] = message["durationMs"] = duration
            results[index] = message
            return end

        async def check() -> None:
            for index, call in enumerate(calls):
                if signal.cancelled:
                    return
                await tell(announce(index))
                try:
                    tool = self._tool(call, truncated)
                    arguments = await self._extensions.before_call(
                        tool, call["id"], tool.check(call["arguments"]), ctx
                    )
                except ToolError as error:
                    # It may have been given up, and only now returned.
                    if index not in results:
                        await tell(conclude(index, to_result(str(error)), True))
                else:
                    ready.append((index, tool, arguments))

        async def run(
            index: int,
            tool: RegisteredTool,
            arguments: dict[str, object],
            updates: asyncio.Queue[ToolExecutionUpdate | None],
            published: asyncio.Event,
        ) -> None:
            # Whatever an extension made of its own cancellation, nothing starts now.
            if signal.cancelled:
                updates.put_nowait(None)
                return
            call = calls[index]
            loop = asyncio.get_running_loop()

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

            returning = asyncio.Event()
            if tool.changes_files:
                supervisor.changes[asyncio.current_task()] = returning
                # Counts if the change is given up before it returns.
                returned[index] = to_result(_tools.HUNG_CHANGE), True
            started[index] = time.perf_counter()
            result: ToolResult
            is_error = False
            try:
                result = await tool.run(
                    arguments, ToolContext(self._cwd, signal, call["id"], progress)
                )
            except ToolError as error:
                result, is_error = to_result(str(error)), True
            except asyncio.CancelledError as error:
                if error.args != (_changes.GIVE_UP,):
                    # Only a change that has not begun ends like this.
                    returned.pop(index, None)
                raise
            finally:
                returning.set()
                # Comes after every update that the tool has sent. Later ones are ignored.
                loop.call_soon(updates.put_nowait, None)
            returned[index] = result, is_error
            await published.wait()
            if index in results:
                # The tool was given up, and only now returned.
                return
            event: ToolResultEvent = {
                "type": "tool_result",
                "toolCallId": call["id"],
                "toolName": call["name"],
                "input": arguments,
                **result,
                "isError": is_error,
            }
            event = await self._extensions.after_call(
                event, ctx, lambda: index not in results
            )
            result = {"content": event["content"]}
            if "details" in event:
                result["details"] = event["details"]
            if "usage" in event:
                result["usage"] = event["usage"]
            if index not in results:
                await tell(conclude(index, result, event["isError"]))

        async def publish(
            index: int,
            updates: asyncio.Queue[ToolExecutionUpdate | None],
            published: asyncio.Event,
        ) -> None:
            try:
                while (update := await updates.get()) and index not in results:
                    await tell(update)
            finally:
                published.set()

        await finish(check())
        work: list[Coroutine[None, None, None]] = []
        for item in ready:
            updates: asyncio.Queue[ToolExecutionUpdate | None] = asyncio.Queue()
            published = asyncio.Event()
            work += [
                run(*item, updates, published),
                publish(item[0], updates, published),
            ]
        await finish(*work)
        aborted = to_result("Operation aborted"), True
        # All of them have a result before an extension hears of the first one.
        rest = {
            index: conclude(index, *returned.get(index, aborted))
            for index in range(len(calls))
            if index not in results
        }
        # As in pi, a call that was never looked at is announced as well.
        await finish(
            *[
                tell(end) if index in announced else tell(announce(index), end)
                for index, end in rest.items()
            ]
        )
        return [results[index] for index in range(len(calls))]

    def _tool(self, call: ToolCall, truncated: bool) -> RegisteredTool:
        """The tool to run the call with. Raises ToolError if it cannot run."""
        name = call["name"]
        if truncated:
            raise ToolError(
                f'Tool call "{name}" was not executed: the response hit '
                "the output token limit, so its arguments may be truncated. "
                "Re-issue the tool call with complete arguments."
            )
        if not (tool := self._tools.get(name)):
            available = ", ".join(self._tools)
            raise ToolError(f"Tool {name} not found. Available tools: {available}")
        if "argumentsError" in call:
            raise ToolError(
                f'Invalid arguments for tool "{name}": {call["argumentsError"]}'
            )
        return tool


class _Supervisor:
    """Runs tools and handlers in tasks that the run can give up.

    In the task of the run itself, an extension could swallow its cancellation.
    """

    def __init__(self, signal: CancelSignal, is_hurried: Callable[[], bool]) -> None:
        self.signal = signal
        self.changes: dict[asyncio.Task[Any] | None, asyncio.Event] = {}
        """Set once the tool of the task, which changes a file, has returned."""
        self._is_hurried = is_hurried
        self.failures: list[BaseException] = []
        """What subscribers and saving raised. For the caller to raise in the end."""
        self._deadline = math.inf
        self._overtime = False

    @contextmanager
    def keep_going(self) -> Generator[None]:
        try:
            yield
        except Exception as error:  # noqa: BLE001
            self.failures.append(error)
            self.signal._set()

    async def finish(self, *work: Coroutine[None, None, None]) -> None:
        """Wait for the work. Once the run is cancelled, only for a limited time."""
        now = asyncio.get_running_loop().time
        if work and self.signal.cancelled:
            self._limit()
            if self._deadline <= now() and not self._overtime:
                # Once, to tell the extensions what became of the calls.
                self._overtime = True
                self._deadline = now() + HURRY_SECONDS
        tasks = [asyncio.create_task(item) for item in work]
        running = set(tasks)
        while running and now() < self._deadline:
            try:
                done, running = await asyncio.wait(
                    running,
                    timeout=None
                    if self._deadline == math.inf
                    else self._deadline - now(),
                    return_when=asyncio.FIRST_EXCEPTION,
                )
            except asyncio.CancelledError:
                self._limit()
                continue
            if self._failed(done):
                self._limit()
        # In the order of the calls, so that events of those given up come in that order.
        for task in tasks:
            task.cancel()
        # A change to a file that has begun goes on after that, and its result counts.
        changing = running & self.changes.keys()
        await self._wait_for_changes(changing)
        # What cleans up when it is cancelled gets a moment for that, and so do the
        # handlers of a change that ended only now.
        end = now() + HURRY_SECONDS
        while running and now() < end:
            with suppress(asyncio.CancelledError):
                done, running = await asyncio.wait(running, timeout=end - now())
                self._failed(done)
        for task in running & changing:
            # Again, because a cancel by the end of the event loop can hide the first one.
            task.cancel(_changes.GIVE_UP)

    async def _wait_for_changes(self, tasks: set[asyncio.Task[None]]) -> None:
        """Give up those that hang. Nothing extends or shortens their time."""
        now = asyncio.get_running_loop().time
        limit = now() + CHANGE_SECONDS
        for task in tasks:
            returned = self.changes[task]
            while not returned.is_set() and now() < limit:
                with suppress(asyncio.CancelledError, TimeoutError):
                    async with asyncio.timeout_at(limit):
                        await returned.wait()
        for task in tasks:
            if not self.changes[task].is_set():
                task.cancel(_changes.GIVE_UP)

    def _limit(self) -> None:
        """Set the signal and the deadline, which only ever moves closer.

        The end of the event loop cancels us too, more than once, but only the caller of
        the prompt can shorten the time.
        """
        self.signal._set()
        seconds = HURRY_SECONDS if self._is_hurried() else GRACE_SECONDS
        limit = asyncio.get_running_loop().time() + seconds
        self._deadline = min(self._deadline, limit)

    def _failed(self, done: set[asyncio.Task[None]]) -> bool:
        errors = [task.exception() for task in done if not task.cancelled()]
        self.failures += [error for error in errors if error]
        return any(errors)


def _user_message(text: str) -> UserMessage:
    return {
        "role": "user",
        "content": [{"type": "text", "text": text}],
        "timestamp": time.time_ns() // 1_000_000,
    }


def _text(message: UserMessage) -> str:
    return "".join(block["text"] for block in message["content"])


def _key(model: Model) -> str:
    """Get the API key, after checking all else that a request needs."""
    if model.api == "anthropic-messages":
        _anthropic.address(model)
    return api_key(model.provider, model.key_variable) if model.key_variable else ""


def _prompt_sections(
    cwd: str, tools: dict[str, RegisteredTool]
) -> dict[str, str | None]:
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
