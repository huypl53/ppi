import asyncio
import os
import time
from collections.abc import Callable
from contextlib import aclosing
from pathlib import Path
from typing import Self

import httpx

from ppi import _anthropic
from ppi._session_file import SessionFile
from ppi._types import (
    AgentEvent,
    Message,
    PpiError,
    SessionBusyError,
    SessionClosedError,
    SystemMessage,
    UserMessage,
)

type Listener = Callable[[AgentEvent], None]


async def create_agent_session(
    *, model: str = "claude-opus-5-6", persist: bool = True
) -> "AgentSession":
    """Create a session, saved under `~/.ppi/sessions` from the first prompt on.

    With `persist=False` it is kept in memory only. Nothing is discovered or trusted
    unless you ask for it.
    """
    try:
        cwd = os.getcwd()
    except FileNotFoundError:
        raise PpiError(
            "The current directory no longer exists. Change to another one."
        ) from None
    return AgentSession(model, cwd, SessionFile(cwd) if persist else None)


class AgentSession:
    """One conversation. Get one from `create_agent_session`, and close it after use."""

    def __init__(self, model: str, cwd: str, file: SessionFile | None) -> None:
        self._model = model
        self._cwd = cwd
        self._file = file
        if file:
            file.append("model_change", save=False, provider="anthropic", modelId=model)
            # shortcut: requests leave the level out, and "medium" is what the default
            # model then uses, but not every older one. Record the level that is sent
            # when it can be chosen (ticket 21).
            file.append("thinking_level_change", save=False, thinkingLevel="medium")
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
        # Its own task, so that close() can stop the run without cancelling the caller.
        self._run = asyncio.create_task(self._answer(text, key))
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
            save = message["role"] != "system"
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
        if not self._messages:
            system = _system_message(self._cwd)
            self._emit({"type": "message_start", "message": system})
            self._record(system)
        self._emit({"type": "message_start", "message": user})
        self._record(user)
        stream = _anthropic.stream(self._client, key, self._model, self._messages)
        async with aclosing(stream):
            async for event in stream:
                if event["type"] == "message_end":
                    self._record(event["message"])
                else:
                    self._emit(event)
        answer = self._messages[-1]
        self._emit({"type": "turn_end", "message": answer})
        self._emit({"type": "agent_end", "messages": self._messages[start:]})
        self._emit({"type": "agent_settled"})


def _system_message(cwd: str) -> SystemMessage:
    return {
        "role": "system",
        "content": "",
        "sections": {
            "preamble": "You are a coding assistant running inside ppi, a coding agent "
            "harness. Help users understand, write and modify code.",
            "tools": "<tools>\n(none)\n</tools>",
            "rules": "<rules>\n- Be concise in your responses\n"
            "- Show file paths clearly when working with files\n</rules>",
            "cwd": f"<cwd>\n{cwd}\n</cwd>",
        },
        "timestamp": time.time_ns() // 1_000_000,
    }
