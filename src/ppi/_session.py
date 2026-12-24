import asyncio
import os
import re
import time
from collections.abc import Callable, Mapping
from contextlib import aclosing
from pathlib import Path
from typing import Self

import httpx

from ppi import _anthropic, _openai, _responses, _tools
from ppi._context import (
    Restored,
    restore,
    system_change,
    with_one_system_message,
    with_user_first,
)
from ppi._http import api_key
from ppi._models import Model, Models, for_model, total_usage, with_unique_ids
from ppi._session_file import SessionFile, current_directory
from ppi._types import (
    AgentEvent,
    AssistantMessage,
    Message,
    ModelNotFoundError,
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


async def create_agent_session(
    *,
    model: str | None = None,
    settings: Mapping[str, object] | None = None,
    persist: bool = True,
    session_file: str | os.PathLike[str] | None = None,
) -> "AgentSession":
    """Create a session, saved under `~/.ppi/sessions` from the first prompt on.

    With `persist=False` it is kept in memory only. `model` is written `provider/id`, or
    as the ID alone if it is a known one, and overrides the default in `settings`.
    Nothing is discovered or trusted unless you ask for it: pass `load_settings()` to
    use the settings file of the user.

    With `session_file` the session continues the one in that file, in the directory and
    with the model of that session. `list_sessions`, `fork_session` and `import_session`
    give such files. Until it is closed, nobody else can continue the same file.
    """
    models = Models(settings or {})
    chosen = None if model is None else models.find(model)
    if session_file is None:
        cwd = current_directory()
        file = SessionFile.new(cwd) if persist else None
        return AgentSession(chosen or models.default(), models, cwd, file)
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
        return AgentSession(
            chosen or models.default(), models, file.cwd, file, restored
        )
    except BaseException:
        file.close()
        raise


class AgentSession:
    """One conversation. Get one from `create_agent_session`, and close it after use."""

    def __init__(
        self,
        model: Model,
        models: Models,
        cwd: str,
        file: SessionFile | None,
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
        self._messages = restored.messages
        self._usage = restored.usage
        self._name = restored.name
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
        self._key = _key(self._model)
        # Its own task, so that close() can stop the run without cancelling the caller.
        self._run = asyncio.create_task(self._answer(text))
        try:
            await self._run
        except asyncio.CancelledError:
            caller = asyncio.current_task()
            if self._closed and not (caller and caller.cancelling()):
                raise SessionClosedError(
                    "The session was closed during the prompt."
                ) from None
            raise
        finally:
            self._run = None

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
        if self._run:
            self._run.cancel()
            await asyncio.wait([self._run])
        if self._file:
            self._file.close()
        await self._client.aclose()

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
        if message["role"] == "assistant":
            self._usage = total_usage([self._usage, message["usage"]])
        self._emit({"type": "message_end", "message": message})

    async def _answer(self, text: str) -> None:
        start = len(self._messages)
        user: UserMessage = {
            "role": "user",
            "content": [{"type": "text", "text": text}],
            "timestamp": time.time_ns() // 1_000_000,
        }
        self._emit({"type": "agent_start"})
        self._emit({"type": "turn_start"})
        if system := system_change(self._messages, _system_message(self._cwd)):
            self._emit({"type": "message_start", "message": system})
            self._record(system)
        self._emit({"type": "message_start", "message": user})
        self._record(user)
        while True:
            # Read together, so that no other provider gets the key after a switch.
            model, key = self._model, self._key
            provider = PROVIDERS[model.api]
            messages = with_one_system_message(self._messages)
            messages = with_user_first(_tools.with_missing_results(messages))
            messages = for_model(messages, model)
            stream = provider.stream(self._client, key, model, messages)
            async with aclosing(stream):
                async for event in stream:
                    if event["type"] == "message_end":
                        self._record(with_unique_ids(event["message"], self._messages))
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
        self._emit({"type": "agent_end", "messages": self._messages[start:]})
        self._emit({"type": "agent_settled"})

    async def _run_tools(self, answer: AssistantMessage) -> list[ToolResultMessage]:
        """Check the calls in order, run them together, record results in that order."""
        calls = [block for block in answer["content"] if block["type"] == "toolCall"]
        results: dict[int, ToolResultMessage] = {}
        ready: list[tuple[int, str, dict[str, object]]] = []

        def finish(
            index: int, text: str, *, is_error: bool, duration: int | None = None
        ) -> None:
            call = calls[index]
            end: ToolExecutionEnd = {
                "type": "tool_execution_end",
                "toolCallId": call["id"],
                "toolName": call["name"],
                "result": {"content": [{"type": "text", "text": text}]},
                "isError": is_error,
            }
            if duration is not None:
                end["durationMs"] = duration
            self._emit(end)
            result: ToolResultMessage = {
                "role": "toolResult",
                "toolCallId": call["id"],
                "toolName": call["name"],
                "content": end["result"]["content"],
                "isError": is_error,
                "timestamp": time.time_ns() // 1_000_000,
            }
            if duration is not None:
                result["durationMs"] = duration
            results[index] = result

        async def run(index: int, name: str, arguments: dict[str, object]) -> None:
            started = time.perf_counter()
            is_error = False
            try:
                text = await _tools.run_tool(name, arguments, self._cwd)
            except _tools.ToolError as error:
                text, is_error = str(error), True
            duration = round((time.perf_counter() - started) * 1000)
            finish(index, text, is_error=is_error, duration=duration)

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
        try:
            async with asyncio.TaskGroup() as group:
                for item in ready:
                    group.create_task(run(*item))
        except BaseExceptionGroup as failed:
            # Only a subscriber can fail here, and its own exception is what we promise.
            raise failed.exceptions[0] from None
        ordered = [results[index] for index in range(len(calls))]
        for result in ordered:
            self._emit({"type": "message_start", "message": result})
            self._record(result)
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
