"""How a request gets to its provider, for the agent and for extensions."""

import asyncio
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from typing import Any

import httpx
from pydantic import TypeAdapter, ValidationError

from ppi import _anthropic, _custom, _openai, _responses
from ppi._context import for_provider, with_user_first
from ppi._contract import problems
from ppi._extensions import ExtensionHost, conversation
from ppi._http import Prepare, ReplyEnd, api_key
from ppi._models import (
    Model,
    Models,
    check_level,
    for_model,
    usable_level,
    with_unique_ids,
)
from ppi._signal import CancelSignal
from ppi._tools import with_missing_results
from ppi._types import (
    AgentMessage,
    AssistantMessage,
    MessageStart,
    MessageUpdate,
    SystemMessage,
    ThinkingLevel,
    Tool,
)

PROVIDERS = {
    "anthropic-messages": _anthropic,
    "openai-completions": _openai,
    "openai-responses": _responses,
}

_TOOLS = TypeAdapter(list[Tool])


def request_key(model: Model) -> str:
    """Get the API key, after checking all else that a request needs."""
    if model.api == "anthropic-messages" and not model._stream_simple:
        _anthropic.address(model)
    return api_key(model.provider, model.key_variable) if model.key_variable else ""


def stream(
    client: httpx.AsyncClient,
    key: str,
    model: Model,
    level: ThinkingLevel,
    system: SystemMessage,
    messages: list[AgentMessage],
    prepare: Prepare,
    size: int | None = None,
) -> AsyncGenerator[MessageStart | MessageUpdate | ReplyEnd]:
    """Ask the model to go on with a conversation of any origin.

    `size` is how many tokens the input has, if that is known better than the providers
    can tell: the room for the output is computed from it.
    """
    context = [system, *map(for_provider, messages)]
    context = with_user_first(with_missing_results(context))
    context = for_model(context, model)
    provider = _custom if model._stream_simple else PROVIDERS[model.api]
    return provider.stream(client, key, model, level, context, prepare, size)


class ModelRegistry:
    """The models of the session: built-in ones, and those of settings and extensions."""

    def __init__(
        self,
        models: Models,
        host: ExtensionHost,
        client: httpx.AsyncClient,
        signal: CancelSignal,
    ) -> None:
        self._models = models
        self._host = host
        self._client = client
        self._signal = signal

    def get_all(self) -> list[Model]:
        """The known models. A provider can have others, which `find` accepts."""
        return self._models.known()

    def find(self, name: str) -> Model:
        """Find `provider/id`, or the ID alone. Raises ModelNotFoundError."""
        return self._models.find(name)

    async def complete(
        self,
        model: Model | str,
        messages: str | Sequence[AgentMessage],
        *,
        system_prompt: str = "",
        tools: Sequence[Tool] = (),
        thinking_level: ThinkingLevel | None = None,
    ) -> AssistantMessage:
        """Ask a model something that does not become part of the conversation.

        A `Model` only names one: a copy of it with other fields changes nothing.

        `messages` is the text of the user, or a conversation without system messages.
        The model only names the tools it wants to call. Nothing runs them.

        As in pi, a provider failure is not raised, and the request is not sent again:
        the answer then has the stopReason "error" and an errorMessage. A missing API key
        raises an APIKeyError.

        When the user interrupts, this returns soon, with the stopReason "aborted". The
        answer has the `usage` in all these cases. Pass it to `pi.append_usage` to count
        it. If the task that awaits this is cancelled instead, the usage is lost.
        """
        self._host.check()
        name = model if isinstance(model, str) else f"{model.provider}/{model.id}"
        # Looked up again, so that a key only goes where its provider is.
        model = self.find(name)
        check_level(thinking_level)
        if not isinstance(system_prompt, str):
            raise TypeError(f"system_prompt must be text, not {system_prompt!r}")
        given = conversation(messages)
        try:
            declared = _TOOLS.validate_python(list(tools), strict=True)
        except ValidationError as error:
            raise TypeError(
                f"These are not tools: {'; '.join(problems(error)[:3])}"
            ) from None
        system: SystemMessage = {
            "role": "system",
            "content": "",
            "sections": {"": system_prompt},
            "toolsAdded": declared,
            "timestamp": 0,
        }
        level = usable_level(
            model, thinking_level or "off", is_chosen=thinking_level is not None
        )
        key = request_key(model)
        # A task of its own, because a provider makes an answer of its cancellation.
        reply = self._host.start(
            None,
            _answer(stream(self._client, key, model, level, system, given, unchanged)),
        )
        interrupted = self._host.start(None, self._signal.wait())
        try:
            await asyncio.wait(
                {reply, interrupted}, return_when=asyncio.FIRST_COMPLETED
            )
            if not reply.done():
                reply.cancel()
            answer = with_unique_ids(await reply, given)
        finally:
            reply.cancel()
            interrupted.cancel()
        assert answer["role"] == "assistant"
        return answer


async def _answer(
    events: AsyncGenerator[MessageStart | MessageUpdate | ReplyEnd],
) -> AgentMessage:
    async with aclosing(events):
        async for event in events:
            if event["type"] == "message_end":
                return event["message"]
    raise AssertionError("a provider always ends its reply")


async def unchanged(payload: dict[str, Any]) -> dict[str, Any]:
    return payload
