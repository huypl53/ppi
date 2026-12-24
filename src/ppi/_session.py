import asyncio
import os
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import aclosing, contextmanager, suppress
from pathlib import Path
from typing import Self

import httpx

from ppi import _anthropic, _changes, _openai, _responses, _tools
from ppi._http import api_key
from ppi._models import Model, Models, for_model, total_usage, with_unique_ids
from ppi._session_file import SessionFile
from ppi._signal import CancelSignal
from ppi._types import (
    AgentEvent,
    AssistantMessage,
    Message,
    PpiError,
    SessionBusyError,
    SessionClosedError,
    SystemMessage,
    ToolExecutionEnd,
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

GRACE_SECONDS = 2.0
"""How long tools may take to clean up and return once the run is cancelled."""

HURRY_SECONDS = 0.1
"""How long they get when the prompt is cancelled a second time."""

CHANGE_SECONDS = 5.0
"""How much longer a change to a file may take that has begun and cannot be stopped."""


async def create_agent_session(
    *,
    model: str | None = None,
    settings: Mapping[str, object] | None = None,
    persist: bool = True,
) -> "AgentSession":
    """Create a session, saved under `~/.ppi/sessions` from the first prompt on.

    With `persist=False` it is kept in memory only. `model` is written `provider/id`, or
    as the ID alone if it is a known one, and overrides the default in `settings`.
    Nothing is discovered or trusted unless you ask for it: pass `load_settings()` to
    use the settings file of the user.
    """
    models = Models(settings or {})
    chosen = models.default() if model is None else models.find(model)
    try:
        cwd = os.getcwd()
    except FileNotFoundError:
        raise PpiError(
            "The current directory no longer exists. Change to another one."
        ) from None
    return AgentSession(chosen, models, cwd, SessionFile(cwd) if persist else None)


class AgentSession:
    """One conversation. Get one from `create_agent_session`, and close it after use."""

    def __init__(
        self, model: Model, models: Models, cwd: str, file: SessionFile | None
    ) -> None:
        self._model = model
        self._models = models
        self._key = ""
        self._cwd = cwd
        self._file = file
        if file:
            file.append(
                "model_change",
                save=False,
                provider=model.provider,
                modelId=model.id,
            )
            # shortcut: requests leave the level out, and "medium" is what the default
            # model then uses, but not every other one. Record the level that is sent
            # when it can be chosen (ticket 21).
            file.append("thinking_level_change", save=False, thinkingLevel="medium")
        self._messages: list[Message] = []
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
        """Tokens and cost of the whole session, in USD."""
        return total_usage(
            message["usage"]
            for message in self._messages
            if message["role"] == "assistant"
        )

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

        Cancelling the task that awaits this stops the run like `abort()`, and only then
        raises CancelledError. Cancelling it again cuts the time for tools short.
        """
        if self._closed:
            raise SessionClosedError(
                "This session is closed. Create a new one to send a prompt."
            )
        if self._run and not self._run.done():
            raise SessionBusyError(
                "The session is still answering another prompt. Wait for that one first."
            )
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

    async def abort(self) -> None:
        """Stop a running prompt, and return once the agent has settled.

        Tools get two seconds to clean up and return, and a change to a file that has
        begun gets five more. As in pi, the prompt then returns normally, and the last
        message has the stopReason "aborted".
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
        """Stop a running prompt and release the connections. Safe to repeat."""
        self._closed = True
        await self.abort()
        await self._client.aclose()

    def _stop(self) -> None:
        if self._run and not self._run.done() and not self._signal.cancelled:
            self._signal.set()
            # Not at once, because a run that has not started yet would never record
            # the user's message.
            asyncio.get_running_loop().call_soon(self._run.cancel)

    def _emit(self, event: AgentEvent) -> None:
        for listener in list(self._listeners):
            listener(event)

    def _record(self, message: Message) -> None:
        """Save a message, and only then tell the subscribers, who may fail."""
        if self._file:
            # The file starts with the first user message, as in pi.
            save = message["role"] != "system"
            self._file.append("message", save=save, message=message)
        self._messages.append(message)
        self._emit({"type": "message_end", "message": message})

    async def _answer(self, text: str, signal: CancelSignal) -> None:
        start = len(self._messages)
        user: UserMessage = {
            "role": "user",
            "content": [{"type": "text", "text": text}],
            "timestamp": time.time_ns() // 1_000_000,
        }
        self._emit({"type": "agent_start"})
        self._emit({"type": "turn_start"})
        if not self._messages:
            system = _system_message(self._cwd)
            self._emit({"type": "message_start", "message": system})
            self._record(system)
        self._emit({"type": "message_start", "message": user})
        self._record(user)
        while True:
            if signal.cancelled and (run := asyncio.current_task()):
                # As in pi, a run that ends during its tools ends with an empty answer.
                # The provider gives up at its first wait, before it sends anything.
                run.cancel()
            # Read together, so that no other provider gets the key after a switch.
            model, key = self._model, self._key
            provider = PROVIDERS[model.api]
            messages = for_model(_tools.with_missing_results(self._messages), model)
            stream = provider.stream(self._client, key, model, messages)
            async with aclosing(stream):
                async for event in stream:
                    if event["type"] == "message_end":
                        self._record(with_unique_ids(event["message"], self._messages))
                    else:
                        self._emit(event)
            answer = self._messages[-1]
            results: list[ToolResultMessage] = []
            assert answer["role"] == "assistant"
            if answer["stopReason"] not in ("error", "aborted"):
                results = await self._run_tools(answer, signal)
            self._emit({"type": "turn_end", "message": answer, "toolResults": results})
            if not results:
                break
            self._emit({"type": "turn_start"})
        self._emit({"type": "agent_end", "messages": self._messages[start:]})
        aborted = answer["stopReason"] == "aborted"
        self._emit({"type": "agent_settled", "aborted": aborted})

    async def _run_tools(
        self, answer: AssistantMessage, signal: CancelSignal
    ) -> list[ToolResultMessage]:
        """Check the calls in order, run them together, record results in that order.

        Once tools run, every call gets a result, also if the run is cancelled or a
        subscriber fails.
        """
        calls = [block for block in answer["content"] if block["type"] == "toolCall"]
        results: dict[int, ToolResultMessage] = {}
        started: dict[int, float] = {}
        ready: list[tuple[int, str, dict[str, object]]] = []

        def finish(index: int, text: str, *, is_error: bool) -> None:
            if index in results:
                # The tool returned after it was given up.
                return
            call = calls[index]
            end: ToolExecutionEnd = {
                "type": "tool_execution_end",
                "toolCallId": call["id"],
                "toolName": call["name"],
                "result": {"content": [{"type": "text", "text": text}]},
                "isError": is_error,
            }
            result: ToolResultMessage = {
                "role": "toolResult",
                "toolCallId": call["id"],
                "toolName": call["name"],
                "content": end["result"]["content"],
                "isError": is_error,
                "timestamp": time.time_ns() // 1_000_000,
            }
            if index in started:
                duration = round((time.perf_counter() - started[index]) * 1000)
                end["durationMs"] = result["durationMs"] = duration
            results[index] = result
            self._emit(end)

        async def run(index: int, name: str, arguments: dict[str, object]) -> None:
            if signal.cancelled:
                return
            started[index] = time.perf_counter()
            is_error = False
            try:
                text = await _tools.run_tool(name, arguments, self._cwd, signal)
            except _tools.ToolError as error:
                text, is_error = str(error), True
            finish(index, text, is_error=is_error)

        for index, call in enumerate(calls):
            self._emit(
                {
                    "type": "tool_execution_start",
                    "toolCallId": call["id"],
                    "toolName": call["name"],
                    "args": call["arguments"],
                }
            )
            try:
                if answer["stopReason"] == "length":
                    raise _tools.ToolError(
                        f'Tool call "{call["name"]}" was not executed: the response hit '
                        "the output token limit, so its arguments may be truncated. "
                        "Re-issue the tool call with complete arguments."
                    )
                arguments = _tools.check_arguments(call)
            except _tools.ToolError as error:
                finish(index, str(error), is_error=True)
            else:
                ready.append((index, call["name"], arguments))
        # Only subscribers can fail here, and saving. The first failure is raised once the
        # other results are recorded.
        failures: list[BaseException] = []

        @contextmanager
        def keep_going() -> Generator[None]:
            try:
                yield
            except Exception as error:  # noqa: BLE001
                failures.append(error)

        now = asyncio.get_running_loop().time
        deadline: float | None = None
        tasks = {asyncio.create_task(run(*item)): item for item in ready}
        running = set(tasks)
        while running and (deadline is None or now() < deadline):
            try:
                done, running = await asyncio.wait(
                    running,
                    timeout=None if deadline is None else deadline - now(),
                    return_when=asyncio.FIRST_EXCEPTION,
                )
            except asyncio.CancelledError:
                signal.set()
                # The end of the event loop cancels us too, more than once, but only the
                # caller of the prompt can shorten the time. Nothing extends it.
                limit = now() + (HURRY_SECONDS if self._hurry else GRACE_SECONDS)
                deadline = min(deadline or limit, limit)
                continue
            for task in done:
                if not task.cancelled() and (error := task.exception()):
                    failures.append(error)
                    signal.set()
                    deadline = deadline or now() + GRACE_SECONDS
        for task in running:
            task.cancel()
        # Only a change that has begun goes on after that. Nothing extends its time either.
        changes = {task for task in running if tasks[task][1] in _tools.CHANGES}
        limit = now() + CHANGE_SECONDS
        while (hung := {task for task in changes if not task.done()}) and now() < limit:
            with suppress(asyncio.CancelledError):
                await asyncio.wait(hung, timeout=limit - now())
        for task in hung:
            task.cancel(_changes.GIVE_UP)
            with keep_going():
                finish(tasks[task][0], _tools.HUNG_CHANGE, is_error=True)
        for task in changes - hung:
            if not task.cancelled() and (error := task.exception()):
                failures.append(error)
        for index in range(len(calls)):
            if index not in results:
                with keep_going():
                    finish(index, "Operation aborted", is_error=True)
        ordered = [results[index] for index in range(len(calls))]
        for result in ordered:
            with keep_going():
                self._emit({"type": "message_start", "message": result})
            with keep_going():
                self._record(result)
        if failures:
            raise failures[0]
        return ordered


def _key(model: Model) -> str:
    """Get the API key, after checking all else that a request needs."""
    if model.api == "anthropic-messages":
        _anthropic.address(model)
    return api_key(model.provider, model.key_variable) if model.key_variable else ""


def _system_message(cwd: str) -> SystemMessage:
    snippets = "\n".join(
        f"- {name}: {tool.snippet}" for name, tool in _tools.TOOLS.items()
    )
    return {
        "role": "system",
        "content": "",
        "sections": {
            "preamble": "You are a coding assistant running inside ppi, a coding agent "
            "harness. Help users inspect files, run commands, and modify code.",
            "tools": f"<tools>\n{snippets}\n</tools>",
            "rules": "<rules>\n- Use bash for file operations like ls, rg, find\n"
            "- Use read to examine files instead of cat or sed.\n"
            "- Use edit for targeted changes. Batch changes to one file in a single "
            "call.\n"
            "- Each edits[].oldText must exactly and uniquely match the original file. "
            "Keep matches short and non-overlapping; merge nearby changes without "
            "including large unchanged regions.\n"
            "- Use write only for new files or complete rewrites.\n"
            "- Be concise in your responses\n"
            "- Show file paths clearly when working with files\n</rules>",
            "cwd": f"<cwd>\n{cwd}\n</cwd>",
        },
        "toolsAdded": [tool.declaration for tool in _tools.TOOLS.values()],
        "timestamp": time.time_ns() // 1_000_000,
    }
