"""Loads extensions, keeps what they register, and calls their event handlers."""

import asyncio
import inspect
import itertools
import os
import re
import time
from collections import Counter
from collections.abc import (
    Awaitable,
    Callable,
    Container,
    Coroutine,
    Iterable,
    Mapping,
    Sequence,
)
from copy import deepcopy
from dataclasses import dataclass, field, replace
from importlib.metadata import EntryPoint
from types import ModuleType
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast, overload

from pydantic import Field, TypeAdapter, ValidationError

from ppi import _audit, _tools
from ppi._contract import (
    CommandContext,
    ExtensionContext,
    RegisteredTool,
    ToolError,
    ToolFunction,
    call,
    checked_extension,
    contained,
    define_tool,
    extended,
    json_copy,
    problems,
)
from ppi._guidance import Resource
from ppi._local import ExtensionFile, Imported, forget, import_file, is_builtin
from ppi._models import Model, Models
from ppi._signal import CancelSignal
from ppi._tools import ExecResult
from ppi._types import (
    AgentEndEvent,
    AgentMessage,
    AgentSettled,
    AgentStart,
    AssistantMessage,
    BeforeAgentStartEvent,
    BeforeAgentStartResult,
    BeforeProviderRequestEvent,
    CompactionResult,
    ContextEvent,
    ContextReplacement,
    CustomMessage,
    ExtensionError,
    InputDecision,
    InputEvent,
    InterruptEvent,
    MessageEnd,
    MessageReplacement,
    MessageStart,
    MessageUpdate,
    NewCustomMessage,
    PpiError,
    SessionBeforeCompactEvent,
    SessionBeforeCompactResult,
    SessionClosedError,
    SessionCompactEvent,
    SessionShutdownEvent,
    SessionStartEvent,
    ThinkingLevel,
    ToolCallDecision,
    ToolCallEvent,
    ToolExecutionEnd,
    ToolExecutionStart,
    ToolExecutionUpdate,
    ToolResultEvent,
    ToolResultMessage,
    ToolResultPatch,
    TurnEndEvent,
    TurnStartEvent,
    UsageRecord,
    UserMessage,
)
from ppi._ui import UserInterface

if TYPE_CHECKING:
    from ppi._custom import StreamFunction
    from ppi._project import Source
    from ppi._session import AgentSession

type Handler[E, R] = Callable[[E, ExtensionContext], Awaitable[R | None] | R | None]
type CommandHandler = Callable[[str, CommandContext], Awaitable[object] | object]
type CompletionFunction = Callable[
    [str],
    Awaitable[dict[str, str] | list[str] | None] | dict[str, str] | list[str] | None,
]
"""See `completions` of `ExtensionAPI.register_command`."""
type Extension = Callable[["ExtensionAPI"], Awaitable[None] | None]
type Notice = (
    SessionStartEvent
    | SessionShutdownEvent
    | InterruptEvent
    | SessionCompactEvent
    | AgentStart
    | AgentEndEvent
    | AgentSettled
    | TurnStartEvent
    | TurnEndEvent
    | MessageStart
    | MessageUpdate
    | ToolExecutionStart
    | ToolExecutionUpdate
    | ToolExecutionEnd
)
"""The events that handlers only observe."""

EVENTS = (
    "session_start",
    "session_shutdown",
    "interrupt",
    "session_before_compact",
    "session_compact",
    "input",
    "before_agent_start",
    "agent_start",
    "agent_end",
    "agent_settled",
    "turn_start",
    "turn_end",
    "message_start",
    "message_update",
    "message_end",
    "context",
    "before_provider_request",
    "tool_call",
    "tool_result",
    "tool_execution_start",
    "tool_execution_update",
    "tool_execution_end",
)

_COMPACTION = TypeAdapter(SessionBeforeCompactResult | None)
_DECISION = TypeAdapter(ToolCallDecision | None)
_PATCH = TypeAdapter(ToolResultPatch | None)
_INPUT = TypeAdapter(InputDecision | None)
_START = TypeAdapter(BeforeAgentStartResult | None)
_REPLACEMENT = TypeAdapter(MessageReplacement | None)
_CONTEXT = TypeAdapter(ContextReplacement | None)
_NEW_MESSAGE = TypeAdapter(NewCustomMessage)
_USAGE = TypeAdapter(UsageRecord)
type _Conversation = UserMessage | AssistantMessage | ToolResultMessage | CustomMessage
_CONVERSATION: TypeAdapter[list[_Conversation]] = TypeAdapter(
    list[Annotated[_Conversation, Field(discriminator="role")]]
)
_PAYLOAD = TypeAdapter(dict[str, Any] | None)


@dataclass(frozen=True)
class CommandInfo:
    """What `AgentSession.prompt` does for a slash and a name.

    It runs a command of an extension, or sends the text of a skill or prompt template.
    """

    name: str
    """What to type after the slash. It ends in ":1", ":2" and so on if extensions share it."""
    description: str
    extension: str | None
    """As in `ExtensionError`. None for a skill or a prompt template."""
    resource: Resource | None = None
    """The file of the skill or the prompt template, if it is one."""


@dataclass(frozen=True)
class FlagInfo:
    """A flag that an extension has registered. See `ExtensionAPI.register_flag`."""

    name: str
    type: type[bool] | type[str]
    default: bool | str | None
    description: str
    extension: str
    """As in `ExtensionError`."""


@dataclass(frozen=True)
class ToolInfo:
    """A tool that the model can have. See `ExtensionAPI.get_all_tools`."""

    name: str
    description: str
    extension: str | None
    """The one whose tool it is, as in `ExtensionError`. None for a tool of ppi itself."""


type Flags = Mapping[str, bool | str]
type FlagChooser = Callable[[list[FlagInfo]], Flags]


class EventBus:
    """Lets the extensions of a session talk to each other, on channels they agree on."""

    def __init__(self, api: "ExtensionAPI") -> None:
        self._api = api

    def emit(self, channel: str, data: object = None) -> None:
        """Call the handlers of the channel. They get the same object, not a copy.

        Those that are not async have run when this returns. It does not wait for others.
        """
        self._api._check()
        self._api._host.publish(channel, data)

    def on(
        self, channel: str, handler: Callable[[Any], object], /
    ) -> Callable[[], None]:
        """Call a function with all data sent on the channel.

        As in pi, this returns a function that ends that, so it is not a decorator. The
        handler may be async. What still runs when the session closes is cancelled.
        """
        if not callable(handler):
            raise TypeError(f'events.on("{channel}") needs a function')
        self._api._check()
        handlers = self._api._host.channels.setdefault(channel, [])
        registered = self._api, handler
        handlers.append(registered)

        def unsubscribe() -> None:
            if registered in handlers:
                handlers.remove(registered)

        return unsubscribe


class ExtensionAPI:
    """What the `extension` function of an extension receives.

    Each session calls the function again, so keep the state of an extension inside of
    it, and not in the module. So does a reload, after which the old instance can do
    nothing any more.

    Call the actions on the event loop, as handlers and async tools do. A tool that is not
    async runs in a thread, where they raise a PpiError. After the session has closed they
    raise a SessionClosedError. Those that need the session also raise a PpiError while
    the extension loads: use `session_start` for them.
    """

    events: EventBus
    """Shared by all extensions of the session."""

    @property
    def name(self) -> str:
        """The name of this extension, as in `ExtensionError` and `ToolInfo`."""
        return self._name

    def get_settings(self) -> dict[str, Any]:
        """A copy of the settings that the session uses, also while the extension loads.

        They are those of the user, with those of a project that is trusted on top, or
        what an application has passed. After a reload, the new instance gets the new ones.
        """
        self._check()
        return deepcopy(self._host.models._settings)

    @property
    def child_options(self) -> dict[str, Any]:
        """What the creator of this child session passed on, by key. Empty elsewhere.

        `create_child_session(options=...)` of the parent gave them, and every extension
        of the child session reads the same copy, also while it loads and after a reload.
        Who does not know a key ignores it, so a gate does not change with them.
        """
        return deepcopy(self._host.child_options)

    def __init__(self, host: "ExtensionHost", name: str) -> None:
        self.events = EventBus(self)
        self._host = host
        self._name = name
        self._description: dict[str, object] = {}
        """What the session records of it, once it has loaded."""
        self._source: Source | None = None
        """What to load for a child session. None if that gets no such extension."""
        self._is_builtin = False
        self._for_child: Callable[[], object] | None = None
        self._from_parent: object = None
        """See `hand_on`."""
        self._imported: Imported | None = None
        """For one from a file."""
        self._has_failed = False
        """Whether it could not be loaded, and so must not do anything."""
        self._registrations: list[Callable[[], None]] | None = []
        """The providers to add once it has loaded. None after that."""
        self._tools: dict[str, RegisteredTool] = {}
        self._extended: dict[str, tuple[dict[str, dict[str, Any]], str]] = {}
        """By tool name, what `extend_tool` has added to it."""
        self._handlers: dict[str, list[Handler[Any, Any]]] = {}
        self._commands: dict[
            str, tuple[CommandHandler, str, CompletionFunction | None]
        ] = {}
        """By name, what each one runs, its description, and what completes it."""
        self._flags: dict[str, FlagInfo] = {}

    @overload
    def register_tool[F: ToolFunction](
        self,
        function: F,
        /,
        *,
        name: str | None = None,
        description: str | None = None,
        parameters: dict[str, Any] | None = None,
        prompt_snippet: str = "",
        prompt_guidelines: list[str] | tuple[str, ...] = (),
        sequential: bool = False,
    ) -> F: ...

    @overload
    def register_tool[F: ToolFunction](
        self,
        /,
        *,
        name: str | None = None,
        description: str | None = None,
        parameters: dict[str, Any] | None = None,
        prompt_snippet: str = "",
        prompt_guidelines: list[str] | tuple[str, ...] = (),
        sequential: bool = False,
    ) -> Callable[[F], F]: ...

    def register_tool(
        self,
        function: ToolFunction | None = None,
        /,
        *,
        name: str | None = None,
        description: str | None = None,
        parameters: dict[str, Any] | None = None,
        prompt_snippet: str = "",
        prompt_guidelines: list[str] | tuple[str, ...] = (),
        sequential: bool = False,
    ) -> object:
        """Let the model call a function. Use it as a decorator or as a method.

        The name, the description and the parameters come from the function's name,
        docstring and type hints. Pydantic's `Annotated[str, Field(description=...)]`
        describes one argument. A parameter of the type `ToolContext` receives the
        context and is hidden from the model.

        With `parameters`, a JSON Schema, the function is called with the arguments as
        one dictionary, and the context.

        It returns a string, a `ToolResult`, or None. To report a failure it raises an
        exception, whose text the model gets as an error, or a `ToolResult` with `isError`. A function that is not async runs in a thread.

        `prompt_snippet` is the tool's line in the list of tools in the system prompt, and
        `prompt_guidelines` are added to the rules there. With `sequential`, no other call
        of the same reply runs at the same time. A child session has replies of its own, so
        there the tool can run at the same time. Lock a file if that must not happen.

        A tool can be registered at any time. The model sees it from the next request on.
        Types must be defined at module level and imported at run time.
        """

        def register[F: ToolFunction](function: F) -> F:
            tool = define_tool(
                function,
                name=name,
                description=description,
                parameters=parameters,
                prompt_snippet=prompt_snippet,
                prompt_guidelines=prompt_guidelines,
                sequential=sequential,
            )
            tool = replace(tool, extension=self._name)
            self._tools[tool.declaration["name"]] = tool
            return function

        return register if function is None else register(function)

    def extend_tool(
        self,
        name: str,
        *,
        parameters: Mapping[str, Mapping[str, Any]],
        description: str = "",
    ) -> None:
        """Add optional arguments to a tool, whoever registered it: ppi, an extension,
        or one that is registered later. Several extensions can extend the same tool.

        `parameters` maps the name of each new argument to its JSON Schema, as in
        `register_tool`. `description` is added after the description of the tool. The
        model gets the extended declaration, and the arguments are checked against it,
        so `tool_call` handlers find the new argument in `event["input"]`. The function
        of the tool never gets it: ppi takes it out after the last handler, so the tool
        keeps its timeouts, limits and result. The session keeps the call as the model
        made it.

        It applies to whichever tool has that name, so the order of loading does not
        matter. An argument that the tool, or an earlier extension, already has is not
        replaced; that is told to `on_extension_error`, as is a tool that no extension
        has registered when the first request is sent. A schema that is not valid raises
        here, as in `register_tool`.
        """
        checked = checked_extension(name, parameters, description)
        earlier, told = self._extended.get(name, ({}, ""))
        self._extended[name] = ({**earlier, **checked}, f"{told} {description}".strip())

    def register_provider(
        self,
        name: str,
        config: Mapping[str, object],
        *,
        stream_simple: "StreamFunction | None" = None,
    ) -> None:
        """Add a provider, whose models are chosen like all others, as `name/id`.

        The config is what `providers` in the settings has for a provider: `baseUrl`,
        `apiKey`, `api` and `models`. The `apiKey` names an environment variable, such as
        "$ACME_KEY". The `api` can also be "anthropic-messages".

        For any other protocol, pass `stream_simple`, an async generator function. It gets
        a `StreamRequest`, sends it, and yields `StreamEvent`s: "text_delta",
        "thinking_delta", "toolcall_end" and "usage", and "done" at the end. It raises an
        exception if the request fails. As in pi, the text of that decides whether the
        request is sent again: "503" or "connection reset" sound as if it helps. The
        `api` is then a name of your own for the protocol.

        For a provider that is built in or in the settings, what you leave out stays as it
        is, with the key and the models. `models` replaces all of them. If two extensions
        register the same name, the last one counts, and nothing of the first.

        Do this while the extension loads, or the models cannot be chosen at the start or
        by a continued session. Later it works too. A prompt that runs goes on with the
        provider as it was.
        """
        self._check()
        add = self._host.models.registration(name, config, stream_simple)
        if self._registrations is None:
            add()
            if self._host.session:
                self._host.session._renew_model()
        else:
            self._registrations.append(add)

    @overload
    def on(
        self, event: Literal["session_start"], /
    ) -> Callable[
        [Handler[SessionStartEvent, None]], Handler[SessionStartEvent, None]
    ]: ...

    @overload
    def on(
        self, event: Literal["session_shutdown"], /
    ) -> Callable[
        [Handler[SessionShutdownEvent, None]], Handler[SessionShutdownEvent, None]
    ]: ...

    @overload
    def on(
        self, event: Literal["session_before_compact"], /
    ) -> Callable[
        [Handler[SessionBeforeCompactEvent, SessionBeforeCompactResult]],
        Handler[SessionBeforeCompactEvent, SessionBeforeCompactResult],
    ]: ...

    @overload
    def on(
        self, event: Literal["session_compact"], /
    ) -> Callable[
        [Handler[SessionCompactEvent, None]], Handler[SessionCompactEvent, None]
    ]: ...

    @overload
    def on(
        self, event: Literal["input"], /
    ) -> Callable[
        [Handler[InputEvent, InputDecision]], Handler[InputEvent, InputDecision]
    ]: ...

    @overload
    def on(
        self, event: Literal["before_agent_start"], /
    ) -> Callable[
        [Handler[BeforeAgentStartEvent, BeforeAgentStartResult]],
        Handler[BeforeAgentStartEvent, BeforeAgentStartResult],
    ]: ...

    @overload
    def on(
        self, event: Literal["agent_start"], /
    ) -> Callable[[Handler[AgentStart, None]], Handler[AgentStart, None]]: ...

    @overload
    def on(
        self, event: Literal["agent_end"], /
    ) -> Callable[[Handler[AgentEndEvent, None]], Handler[AgentEndEvent, None]]: ...

    @overload
    def on(
        self, event: Literal["interrupt"], /
    ) -> Callable[[Handler[InterruptEvent, None]], Handler[InterruptEvent, None]]: ...

    @overload
    def on(
        self, event: Literal["agent_settled"], /
    ) -> Callable[[Handler[AgentSettled, None]], Handler[AgentSettled, None]]: ...

    @overload
    def on(
        self, event: Literal["turn_start"], /
    ) -> Callable[[Handler[TurnStartEvent, None]], Handler[TurnStartEvent, None]]: ...

    @overload
    def on(
        self, event: Literal["turn_end"], /
    ) -> Callable[[Handler[TurnEndEvent, None]], Handler[TurnEndEvent, None]]: ...

    @overload
    def on(
        self, event: Literal["message_start"], /
    ) -> Callable[[Handler[MessageStart, None]], Handler[MessageStart, None]]: ...

    @overload
    def on(
        self, event: Literal["message_update"], /
    ) -> Callable[[Handler[MessageUpdate, None]], Handler[MessageUpdate, None]]: ...

    @overload
    def on(
        self, event: Literal["message_end"], /
    ) -> Callable[
        [Handler[MessageEnd, MessageReplacement]],
        Handler[MessageEnd, MessageReplacement],
    ]: ...

    @overload
    def on(
        self, event: Literal["context"], /
    ) -> Callable[
        [Handler[ContextEvent, ContextReplacement]],
        Handler[ContextEvent, ContextReplacement],
    ]: ...

    @overload
    def on(
        self, event: Literal["before_provider_request"], /
    ) -> Callable[
        [Handler[BeforeProviderRequestEvent, dict[str, Any]]],
        Handler[BeforeProviderRequestEvent, dict[str, Any]],
    ]: ...

    @overload
    def on(
        self, event: Literal["tool_call"], /
    ) -> Callable[
        [Handler[ToolCallEvent, ToolCallDecision]],
        Handler[ToolCallEvent, ToolCallDecision],
    ]: ...

    @overload
    def on(
        self, event: Literal["tool_result"], /
    ) -> Callable[
        [Handler[ToolResultEvent, ToolResultPatch]],
        Handler[ToolResultEvent, ToolResultPatch],
    ]: ...

    @overload
    def on(
        self, event: Literal["tool_execution_start"], /
    ) -> Callable[
        [Handler[ToolExecutionStart, None]], Handler[ToolExecutionStart, None]
    ]: ...

    @overload
    def on(
        self, event: Literal["tool_execution_update"], /
    ) -> Callable[
        [Handler[ToolExecutionUpdate, None]], Handler[ToolExecutionUpdate, None]
    ]: ...

    @overload
    def on(
        self, event: Literal["tool_execution_end"], /
    ) -> Callable[
        [Handler[ToolExecutionEnd, None]], Handler[ToolExecutionEnd, None]
    ]: ...

    def on(self, event: str, /) -> Callable[[Handler[Any, Any]], Handler[Any, Any]]:
        """Decorate a function to be called with every such event and the context.

        Handlers run one after another, in the order in which extensions were loaded. One
        that is not async runs on the event loop, so it must be quick. Each gets its own
        copy of the event, with what earlier handlers changed. An error in a handler is
        reported, and its change does not count.

        - `session_start`: the session is ready. `session_shutdown`: it closes, also after
          Ctrl-C or a termination signal. Release processes and connections there. All
          handlers of it together get two seconds. A reload ends the extensions with the
          one and starts the new ones with the other, and both then have the `reason`
          "reload". So does the user who leaves the session for another one, with the
          `reason` "new" or "resume". Otherwise it is "startup" and "quit".
        - `interrupt`: the user has pressed Ctrl-C, or an application has stopped a prompt
          or called `abort()`. Stop what you do in the background, if the user expects
          that. What belongs to a run has `ctx.signal` for this. It also comes if no
          prompt runs, but not for `ctx.abort()`.
        - `session_before_compact`: the older part of the conversation is about to be
          summarized. Return `{"cancel": True}` to prevent that, or your own summary as
          `{"compaction": {"summary": "...", "firstKeptEntryId": "...",
          "tokensBefore": 0}}`, with the last two from `event["preparation"]`. If the
          preparation has `requestEntryId`, ppi keeps that message of the user word for
          word after your summary too, as long as you leave `firstKeptEntryId` as it was
          proposed. As in pi, the last summary counts, and `before_provider_request` does
          not get the request that ppi makes for its own. `session_compact`: the summary
          is saved.
        - `input`: the user, or `send_user_message`, sent a text. Return
          `{"action": "transform", "text": "..."}` to change it, or
          `{"action": "handled"}` so that the agent does not see it.
        - `before_agent_start`: return a `message` to add, a `systemPrompt` to use until
          the agent settles, or both.
        - `agent_start`, `agent_end`: only for information. They come again if queued
          messages go on after `agent_end`, or if the request is sent again because the
          provider failed for now. `input` and `before_agent_start` do not come again
          then. `agent_settled` comes once, at the very end. After an abort all handlers
          share two seconds. If those of `turn_end` and `agent_end` use them up, no
          extension gets `agent_settled`.
        - `turn_start`, `turn_end`: only for information. A turn is one answer and its
          tools.
        - `message_start`, `message_update`: only for information. `message_end`: return
          `{"message": {...}}` to replace the message before it is saved. It must keep
          its role, and the result of a tool its `toolCallId`. If the handler fails or is
          interrupted, the message is saved as it was. If you change a system message,
          ppi, like pi, adds one with its own text again before the next turn.
        - `context`: before each request. Change `event["messages"]`, or return
          `{"messages": [...]}`, to send something else. The session stays as it is, and
          as in pi, the request for the summary of a compaction has all of it.
          System messages are not included.
        - `before_provider_request`: the body of the request, in the format of the API.
          Change `event["payload"]` or return another one.
        - `tool_call`: before a tool runs. Change `event["input"]`, or block the call by
          returning `{"block": True, "reason": "..."}`. An error in the handler blocks it.
          The input has the changes of the extensions that were loaded before this one.
          Those after it can still change it, so load a permission gate last.
          The input includes the defaults of the function's own arguments, if JSON can
          hold them. It lacks a `default_factory`, the defaults inside of a nested model,
          and what a tool with `parameters` does about arguments that are left out.
        - `tool_result`: after a tool has run. Return the fields to replace, such as
          `{"content": [...]}`. If the handler fails or is
          interrupted, the model gets the original result. For `edit` and `write`, they
          run before the next change of the reply is made, so they see the file as this
          change left it.
        - `tool_execution_start`, `tool_execution_update`, `tool_execution_end`: only
          for information.
        """
        if event not in EVENTS:
            raise ValueError(
                f'There is no event "{event}". The events are: {", ".join(EVENTS)}'
            )

        def register(handler: Handler[Any, Any]) -> Handler[Any, Any]:
            if not callable(handler):
                raise TypeError(f'on("{event}") needs a function, not {handler!r}')
            self._handlers.setdefault(event, []).append(handler)
            return handler

        return register

    def register_command[F: CommandHandler](
        self,
        name: str,
        /,
        *,
        description: str | None = None,
        completions: CompletionFunction | None = None,
    ) -> Callable[[F], F]:
        """Decorate a function that runs when the user types `/name`.

        It is called with the rest of the line, or an empty string, and the context. It
        shows what it has to say with `ctx.ui`, or calls `send_user_message` to let the
        model answer. The description is by default the first line of its docstring.

        It runs at once, also while the agent works, and `input` handlers do not get it.
        `ctx.signal` is its own, and not that of the agent: it is set when the command is
        interrupted or the session closes. A function that is not async runs on the event
        loop, so it must be quick. An error is reported.

        `completions` offers what can follow the name while the user types. It gets what
        is there so far, and returns a list of texts, or a dict with a description for
        each. As in pi, it chooses those that fit, and the chosen one replaces all that
        follows the name. It is called at every key, so it must be quick or async. An
        async one is cancelled when the user types on. Only its first error is reported.

        As in pi, all commands stay if extensions use the same name: they become `/name:1`,
        `/name:2` and so on, in the order in which the extensions were loaded. One of a
        built-in extension is left out instead. In a conversation, the commands of ppi
        itself win over one with the same name.
        """
        if not isinstance(name, str) or not re.fullmatch(r"\w[\w:.-]*", name):
            raise ValueError(
                f"{name!r} cannot be the name of a command. Use letters, digits, "
                "underscores, dashes, dots and colons, without the slash."
            )
        if completions is not None and not callable(completions):
            raise TypeError(
                f'The completions of command "{name}" must be a function, not '
                f"{completions!r}"
            )

        def register(function: F) -> F:
            if not callable(function):
                raise TypeError(f'Command "{name}" needs a function, not {function!r}')
            text = description
            if text is None:
                text, *_ = (inspect.getdoc(function) or "").split("\n")
            self._commands[name] = function, " ".join(text.split()), completions
            return function

        return register

    def register_flag(
        self,
        name: str,
        /,
        *,
        type: type[bool] | type[str] = bool,
        default: bool | str | None = None,
        description: str = "",
    ) -> None:
        """Add an option to the command line: `--name`, or `--name VALUE` with `type=str`.

        Call it while the extension loads, because the command line is read right after
        that. As in pi, extensions that register the same flag all get its value. An
        option of `ppi` itself wins over a flag with the same name.
        """
        if self._host.session:
            raise PpiError(
                f'The flag "{name}" comes too late: the command line has been read. '
                "Register it in extension() itself, and not in a handler."
            )
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][\w-]*", name):
            raise ValueError(
                f"{name!r} cannot be the name of a flag. Use letters, digits, "
                "underscores and dashes, without the leading dashes."
            )
        if type not in (bool, str):
            raise TypeError(f'The type of flag "{name}" must be bool or str')
        if default is not None and not isinstance(default, type):
            raise TypeError(
                f'The default of flag "{name}" must be of the type {type.__name__}, not '
                f"{default!r}"
            )
        other = self._host.flags().get(name)
        if other and other.type is not type:
            raise ValueError(
                f'The extension "{other.extension}" has already registered the flag '
                f'"{name}" with the type {other.type.__name__}'
            )
        self._flags[name] = FlagInfo(
            name, type, default, " ".join(description.split()), self._name
        )

    def get_flag(self, name: str) -> bool | str | None:
        """What the user chose for a flag of this extension, or else its default.

        While the extension loads, it is always the default. As in pi, it is None for a
        flag that this extension has not registered.
        """
        if name not in self._flags:
            return None
        return self._host.flag_values.get(name, self._flags[name].default)

    def send_message(
        self,
        message: NewCustomMessage,
        *,
        trigger_turn: bool | None = None,
        deliver_as: Literal["steer", "followUp", "nextTurn"] = "steer",
    ) -> None:
        """Add a message to the conversation. The model reads it, as if from the user.

        While the agent works, `deliver_as` says when the model gets it: with `steer`
        before its next answer, with `followUp` once it would otherwise stop, and with
        `nextTurn` together with the next prompt. As in pi, that one is lost if the
        session closes before. With `trigger_turn=False` it is only
        added at the end of the turn, or of a compaction that runs, and does not make the
        agent go on.

        If the agent does not work, the message is added at once. The model answers it
        only with `trigger_turn=True`. `nextTurn` waits for the next prompt here, too.
        """
        self._session._send_message(
            self._name, new_message(message), trigger_turn, deliver_as
        )

    def send_user_message(
        self, text: str, *, deliver_as: Literal["steer", "followUp"] | None = None
    ) -> None:
        """Send a message as if the user had typed it. The model always answers it.

        While the agent works, `deliver_as` is needed: `steer` sends it before the next
        answer, `followUp` once the agent would otherwise stop. The agent works as soon as
        a first message has been sent. `input` handlers get the text first, with the
        source "extension". What goes wrong then is reported.
        """
        self._session._send_user_message(self._name, text, deliver_as)

    def clear_queue(self) -> bool:
        """Take back what this extension has sent and the agent has not got to yet.

        Returns whether there was anything. That is what waits as `steer` or `followUp`,
        which stays after an interrupt and would come with the next prompt. What was sent
        with `nextTurn` stays.
        """
        return self._session._clear_queue_of(self._name)

    def append_entry(self, custom_type: str, data: object = None) -> None:
        """Save data in the session. It must fit in JSON. The model does not see it.

        The type "ppi.audit" is for what ppi itself records.

        `ctx.session.get_branch()` has it, also when the session is continued later.
        As with all entries, the file is only created with the first prompt.
        """
        if not isinstance(custom_type, str):
            raise TypeError("append_entry needs the name of a type and then the data")
        if custom_type == _audit.TYPE:
            raise ValueError(
                f'"{_audit.TYPE}" is for what ppi itself records. Use a type of your own.'
            )
        self._session._append_entry(custom_type, _fitting(data, "The data"))

    def append_usage(self, record: UsageRecord) -> None:
        """Count what the extension itself used a model for in the usage of the session.

        Pass the `usage` of the answer from `ctx.models.complete`, also of one that failed
        or was aborted. A tool can return it as `usage` instead: do not do both. As with
        all entries, the file is only created with the first prompt.
        """
        try:
            _USAGE.validate_python(record, strict=True)
        except ValidationError as error:
            raise TypeError(
                f"This is not a usage record: {'; '.join(problems(error)[:3])}"
            ) from None
        usage = record["usage"]
        names = ("input", "output", "cacheRead", "cacheWrite")
        counts = [*(usage[name] for name in names), usage["totalTokens"]]
        if min(*counts, *(usage["cost"][name] for name in (*names, "total"))) < 0:
            raise ValueError("This is not a usage record: a number is below zero")
        self._session._append_usage(_fitting(record, "The usage record"))

    def set_model(self, model: Model | str) -> None:
        """Switch the session to a model, as `provider/id` or from `ctx.models`.

        The session records it. A request that runs keeps its model, and the next one uses
        the new one. Raises an APIKeyError if its key is missing, and changes nothing.
        """
        name = model if isinstance(model, str) else f"{model.provider}/{model.id}"
        self._session._set_model(name, _audit.acting_for(self._name))

    def get_thinking_level(self) -> ThinkingLevel:
        """The level that the next request asks the model for."""
        return self._session.thinking_level

    def set_thinking_level(self, level: ThinkingLevel) -> None:
        """Choose how much the model is asked to think, from the next request on.

        The session records it. A request that runs keeps its level, and the next one
        uses the new one. If the model does not have the level, it gets the one that
        `--thinking` would give it. Raises a `ValueError` for a level that is unknown,
        and changes nothing then.
        """
        self._session._set_thinking_level(level, _audit.acting_for(self._name))

    def get_active_tools(self) -> list[str]:
        """The names of the tools that the model may call."""
        return list(self._session._active_tools())

    def get_all_tools(self) -> list[ToolInfo]:
        """The tools of ppi and of all extensions, also those that are not active.

        If several extensions have registered the same name, it is the one that counts,
        and the others are told so through `on_extension_error`, once each. A tool that
        `extend_tool` has added arguments to has the extended description.
        Those that `--tools` leaves out are missing.
        """
        return [
            ToolInfo(name, tool.declaration["description"], tool.extension)
            for name, tool in self._session._all_tools().items()
        ]

    def set_active_tools(self, names: Sequence[str]) -> None:
        """Choose the tools that the model may call from the next turn on.

        As in pi, unknown names are ignored, and a tool that is registered later is
        active.
        """
        if isinstance(names, str):
            raise TypeError("set_active_tools needs a list of names, not one string")
        self._session._set_active_tools(self._name, names)

    def hand_on(self, state: Callable[[], object], /) -> object:
        """Give what this instance remembers to the one in each child session.

        `state` is called whenever a child session is created. What it returns must fit in
        JSON. The instance there gets a copy as the result of its own `hand_on`, already
        while it loads. That is None in a session that is no child session. A later call
        replaces `state`. If `state` fails, the child session is not created.

        It stays in memory, so the model cannot change it.
        """
        self._check()
        self._for_child = state
        return deepcopy(self._from_parent)

    async def create_child_session(
        self,
        *,
        session_dir: str | os.PathLike[str] | None = None,
        model: str | None = None,
        thinking_level: ThinkingLevel | None = None,
        tools: Sequence[str] | None = None,
        append_system_prompt: str = "",
        ui: UserInterface | None = None,
        options: Mapping[str, object] | None = None,
    ) -> "AgentSession":
        """Create a session for a part of the work. `AgentSession` has the details.

        It has new instances of all extensions, so that a permission gate works there as
        well. Of the built-in ones it only gets `check`, `loop_guard`, `fallback` and
        `presets`. It is not created if one does not load or start, or does less than here.
        Its extensions read `options` with `child_options`.
        """
        child = await self._session.create_child_session(
            session_dir=session_dir,
            model=model,
            thinking_level=thinking_level,
            tools=tools,
            append_system_prompt=append_system_prompt,
            ui=ui,
            options=options,
        )
        # So that no extension reads there what another one took out.
        child._is_of_extension = True
        return child

    def check_child_session(self, child: "AgentSession", /) -> None:
        """Raise a PpiError if a child session may do what is no longer allowed here.

        Call it right before each further prompt of a child session that you keep: a tool
        can have been turned off since, or a permission gate switched on. `AgentSession`
        has the details.
        """
        self._session.check_child_session(child)

    async def exec(
        self,
        command: str,
        args: Sequence[str] = (),
        *,
        signal: CancelSignal | None = None,
        timeout: float | None = None,  # noqa: ASYNC109, it does not raise
        cwd: str | None = None,
    ) -> ExecResult:
        """Run a program without a shell, and return its output and exit code.

        It does not raise if the program fails, takes too long or cannot be started. Pass
        `ctx.signal` so that it stops when the user interrupts. After that, and after
        `timeout` seconds, it and all it started get one second to clean up. The end of
        the session stops it at once.
        """
        self._check()
        if isinstance(args, str):
            raise TypeError("exec needs a list of arguments, not one string")
        if timeout is not None and not timeout > 0:
            raise ValueError("The timeout must be more than 0 seconds")
        work = _tools.execute([command, *args], cwd or self._host.cwd, signal, timeout)
        return await self._host.start(self, work)

    def _check(self) -> None:
        """Raise if the extension cannot use its API here and now."""
        if self._has_failed:
            raise PpiError(
                "This extension could not be loaded, so it cannot do anything. Fix the "
                "error that was reported for it."
            )
        self._host.check()

    @property
    def _session(self) -> "AgentSession":
        self._check()
        if not self._host.session:
            raise PpiError(
                "The session does not exist while its extensions load. Do this in a "
                "handler, for example of session_start."
            )
        return self._host.session


def new_message(message: NewCustomMessage) -> CustomMessage:
    """Raises TypeError if the extension passed something else."""
    try:
        given = _NEW_MESSAGE.validate_python(message)
    except ValidationError as error:
        raise TypeError(
            f"This is not a message: {'; '.join(problems(error))}"
        ) from None
    content = given["content"]
    custom: CustomMessage = {
        "role": "custom",
        "customType": given["customType"],
        "content": [{"type": "text", "text": content}]
        if isinstance(content, str)
        else content,
        "display": given["display"],
        "timestamp": time.time_ns() // 1_000_000,
    }
    if "details" in given:
        custom["details"] = _fitting(given["details"], "The details of the message")
    return custom


def conversation(messages: str | Sequence[AgentMessage]) -> list[AgentMessage]:
    """Raises TypeError if the extension passed something else."""
    if isinstance(messages, str):
        return [
            {
                "role": "user",
                "content": [{"type": "text", "text": messages}],
                "timestamp": time.time_ns() // 1_000_000,
            }
        ]
    given = list(messages)
    try:
        _CONVERSATION.validate_python(given, strict=True)
    except ValidationError as error:
        raise TypeError(
            f"These are not messages: {'; '.join(problems(error)[:3])}"
        ) from None
    return _fitting(given, "The messages")


def _state(api: ExtensionAPI) -> object:
    if not api._for_child:
        return None
    try:
        with contained():
            return _fitting(api._for_child(), "What it hands on")
    except Exception as error:  # noqa: BLE001
        raise ExtensionError(api._name, "hand_on", error) from error


def _fitting[T](value: T, what: str) -> T:
    try:
        return json_copy(value)
    except (TypeError, ValueError, RecursionError) as error:
        raise TypeError(f"{what} must fit in JSON: {error}") from None


@dataclass
class CompactionDecision:
    """What `session_before_compact` handlers want."""

    cancel: bool = False
    result: CompactionResult | None = None
    instructed: list[dict[str, object]] = field(default_factory=list)
    """What to record of the handlers that added instructions, with what comes of them."""


@dataclass
class AgentStartChanges:
    """What `before_agent_start` handlers want."""

    messages: list[CustomMessage] = field(default_factory=list)
    system_prompt: str | None = None


_DECIDING = (
    "input",
    "before_agent_start",
    "context",
    "before_provider_request",
    "message_end",
    "tool_call",
    "tool_result",
    "session_before_compact",
)
"""The events whose handlers can prevent or change something, and not only watch."""

_ADDS_TO_BASH = "builtin:background"
"""Its `bash` runs a command as that of ppi does, so a child session may have that one."""

_IN_CHILDREN = (
    "builtin:check",
    "builtin:loop_guard",
    "builtin:fallback",
    "builtin:presets",
)
"""The built-in extensions that child sessions get: those that serve the work, and not the
conversation with the user."""


class ExtensionHost:
    def __init__(
        self,
        report: Callable[[ExtensionError], None],
        cwd: str,
        models: Models,
        handed: Sequence[object] = (),
        child_options: Mapping[str, object] = {},
    ) -> None:
        self.handed = handed
        """What the extensions of a child session get from those of its parent, in the
        order in which they load. Two can have the same name."""
        self.child_options = dict(child_options)
        """What the creator of this child session passed on. See `ExtensionAPI.child_options`."""
        self._report = report
        self.models = models
        self._loaded: list[ExtensionAPI] = []
        self._loop = asyncio.get_running_loop()
        self.cwd = cwd
        self.session: AgentSession | None = None
        self.flag_values: Flags = {}
        self.channels: dict[
            str, list[tuple[ExtensionAPI, Callable[[Any], object]]]
        ] = {}
        self._tasks: dict[asyncio.Task[Any], ExtensionAPI | None] = {}
        self._closed = False
        self._cannot_complete: set[str] = set()
        """The commands whose `completions` have failed, which is reported once."""
        self._told: set[tuple[ExtensionAPI, str, str | None, str]] = set()
        """Which registrations without effect have been told of, each once."""
        self._modules: list[str] = []
        self.failed: ExtensionError | None = None
        """Of the first extension that could not be loaded."""

    def check(self) -> None:
        """Raise if no extension can use its API here and now."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not self._loop:
            raise PpiError(
                "An extension called ppi from another thread, which is also where a tool "
                "runs that is not async. Make the tool async, or use the event loop's "
                "call_soon_threadsafe()."
            )
        if self._closed:
            raise SessionClosedError(
                "The session of this extension is closed, or was reloaded with a new "
                "instance of it. End what the extension does in the background in a "
                "session_shutdown handler."
            )

    def publish(self, channel: str, data: object) -> None:
        for api, handler in list(self.channels.get(channel, ())):
            # With what the one that calls it is doing.
            who = {**_audit.actor(), "extension": api._name, "channel": str(channel)}
            with _audit.acting(who):
                try:
                    with contained():
                        result = handler(data)
                except Exception as error:  # noqa: BLE001
                    self.report(api._name, channel, error, is_handler=True)
                else:
                    if isinstance(result, Awaitable):
                        self._spawn(api, channel, call(lambda result=result: result))

    def _spawn(
        self, api: ExtensionAPI, doing: str, work: Coroutine[Any, Any, object]
    ) -> None:
        """Run work of an extension that nobody waits for, and report its failure."""

        async def run() -> None:
            try:
                await work
            except Exception as error:  # noqa: BLE001
                self.report(api._name, doing, error, is_handler=True)

        # If it did not start before it was cancelled.
        self.start(api, run()).add_done_callback(lambda _: work.close())

    def start[T](
        self, api: ExtensionAPI | None, work: Coroutine[Any, Any, T]
    ) -> asyncio.Task[T]:
        """Run work of an extension. It is cancelled when the session closes.

        Without `api`, nobody knows which one it is for.
        """
        task = asyncio.create_task(work)
        self._tasks[task] = api
        task.add_done_callback(self._tasks.pop)
        return task

    def report(
        self, name: str, doing: str, error: Exception, *, is_handler: bool = False
    ) -> None:
        """Report a failure that no caller waits for, and record that of a handler."""
        try:
            try:
                if is_handler and self.session:
                    self.session._note("handler_failed", error=type(error).__name__)
            finally:
                self._report(ExtensionError(name, doing, error))
        except Exception as failure:  # noqa: BLE001
            if self.session:
                self.session._fail(failure)

    def _tell(self, error: ExtensionError) -> None:
        """Report a registration that has no effect, which stops nothing."""
        try:
            self._report(error)
        except Exception as failure:  # noqa: BLE001, the one told decides
            if self.session:
                self.session._fail(failure)

    async def close(self, seconds: float) -> None:
        """Refuse all calls from now on, and end what runs in the background."""
        self._closed = True
        self.channels.clear()
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.wait(self._tasks, timeout=seconds)
        for module in self._modules:
            forget(module)

    async def load_all(self, found: "Sequence[Source]") -> None:
        for index, source in enumerate(found):
            await self.load(source, self.handed[index] if self.handed else None)

    async def load(self, source: "Source", handed: object = None) -> None:
        """Add one extension, or report why that is not possible and add nothing."""
        if isinstance(source, ExtensionFile):
            name = source.name
        elif isinstance(source, EntryPoint):
            dist = source.dist
            package = f"{_audit.package_identity(dist)[0]}:" if dist else ""
            name = f"{package}{source.name}"
        else:
            code = _audit.code_of(source)
            name = f"{getattr(code, '__module__', '')}.{code.__qualname__}"
        api = ExtensionAPI(self, name)
        api._from_parent = handed
        api._is_builtin = is_builtin(source)
        if not api._is_builtin or name in _IN_CHILDREN:
            api._source = source
        origin: Imported | EntryPoint | Extension
        try:
            # Tasks that it starts now inherit this.
            with _audit.acting({"extension": name}):
                if isinstance(source, ExtensionFile):
                    origin = await _call(import_file, source)
                    api._name, api._imported = origin.file.name, origin
                    api._source = origin.file
                    self._modules.append(origin.module.__name__)
                    function = _entry_function(origin.module)
                else:
                    origin = source
                    is_entry = isinstance(source, EntryPoint)
                    function = await _call(source.load) if is_entry else source
            with _audit.acting({"extension": api._name}):
                await _call(function, api)
        except Exception as error:  # noqa: BLE001, one extension must not stop the agent
            api._has_failed = True
            for handlers in self.channels.values():
                handlers[:] = [item for item in handlers if item[0] is not api]
            for task, owner in self._tasks.items():
                if owner is api:
                    task.cancel()
            failure = ExtensionError(api._name, None, error)
            self.failed = self.failed or failure
            self._report(failure)
        else:
            for add in api._registrations or ():
                add()
            api._registrations = None
            api._description = _audit.describe_extension(api._name, origin)
            self._loaded.append(api)

    def descriptions(self) -> list[dict[str, object]]:
        """Which code each loaded extension consists of, for the audit."""
        return [api._description for api in self._loaded]

    def names(self) -> list[str]:
        return [api._name for api in self._loaded]

    def tools(self) -> dict[str, RegisteredTool]:
        """The first extension to register a name wins; each other one is told so."""
        tools: dict[str, RegisteredTool] = {}
        for name, api in self._owners().items():
            tools[name] = api._tools[name]
        return tools

    def extended(
        self, tools: Mapping[str, RegisteredTool]
    ) -> dict[str, RegisteredTool]:
        """The tools with what `extend_tool` has added to each, as of now.

        An argument that exists is left as it is, and that is told once.
        """
        result = dict(tools)
        for api in self._loaded:
            for name, (parameters, description) in api._extended.items():
                if tool := result.get(name):
                    tool, existing = extended(
                        tool, parameters, description, _described(api)
                    )
                    result[name] = tool
                    for key in existing:
                        self._no_effect(api, name, argument=key, whose=tool.whose(key))
        return result

    def unknown_extensions(self, tools: Iterable[str]) -> None:
        """Tell once of each extended tool that nothing has registered."""
        for api in self._loaded:
            for name in api._extended:
                if name not in tools:
                    self._no_effect(api, name, whose="")

    def _no_effect(
        self,
        api: ExtensionAPI,
        name: str,
        *,
        whose: str = "",
        argument: str | None = None,
    ) -> None:
        """Tell, once in this session, that a registration of `api` has no effect.

        `whose` says who has the tool or the argument that is in the way.
        """
        key = (api, name, argument, whose)
        if key in self._told:
            return
        self._told.add(key)
        if argument:
            event = "extend_tool"
            doing = (
                f'cannot add the argument "{argument}" to the tool "{name}", which has '
                "no effect"
            )
            text = f"{whose} has that argument already, and it is not replaced. Use another name for the argument."
        elif whose:
            event = "register_tool"
            doing = f'registered the tool "{name}", which has no effect'
            text = (
                f"{whose} has a tool of that name, and the first one wins. Give it "
                "another name, load it before that extension, or extend that tool with "
                "extend_tool()."
            )
        else:
            event = "extend_tool"
            doing = f'extends the tool "{name}", which has no effect'
            text = "No tool of that name is registered. Check the name, or register the tool."
        self._tell(ExtensionError(api._name, event, PpiError(text), doing=doing))

    def for_child(self) -> "list[Source]":
        """The same code for a child session, whatever became of the files."""
        return [api._source for api in self._loaded if api._source is not None]

    def to_hand_on(self) -> list[object]:
        """What they give to their instances in a child session, as of now."""
        return [_state(api) for api in self._loaded if api._source is not None]

    def check_child(self, child: "ExtensionHost", tools: Iterable[str]) -> None:
        """Raise if extensions do less in the child session than here, as of now.

        One of them may be a permission gate. `tools` are those that the child can have.
        """
        own = [api for api in self._loaded if api._source is not None]
        copies: dict[ExtensionAPI | None, ExtensionAPI] = dict(
            zip(own, child._loaded, strict=True)
        )
        for api, copy in zip(own, child._loaded, strict=True):
            if copy._imported and copy._imported.refused:
                raise copy._imported.refused
            for event in _DECIDING:
                if len(copy._handlers.get(event, ())) < len(
                    api._handlers.get(event, ())
                ):
                    raise PpiError(
                        f'The extension "{api._name}" has fewer {event} handlers in the '
                        "child session than in its parent, so a permission gate could be "
                        "missing there. An extension must register them each time its "
                        "function is called, and not only once for the process, or later "
                        "in a command. Repair it, and then /reload."
                    )
        ours, theirs = self._owners(), child._owners()
        for name in tools:
            owner, other = ours.get(name), theirs.get(name)
            if owner and owner._is_builtin and owner._name == _ADDS_TO_BASH:
                owner = None
            if other is not copies.get(owner, owner):
                raise PpiError(
                    f'The tool "{name}" is that of {_described(owner)} in the parent, '
                    f"but that of {_described(other)} in the child session. An extension "
                    "must register its tools each time its function is called, and of the "
                    "built-in extensions a child session gets only some. Repair it and "
                    "then /reload, or leave the tool out with `tools`."
                )

    def check_handed_on(
        self, child: "ExtensionHost", tools: Iterable[str], active: Container[str]
    ) -> None:
        """Raise if a child session does not know what was restricted here since."""
        own = [api for api in self._loaded if api._source is not None]
        states = zip(own, child.handed, self.to_hand_on(), strict=True)
        changed = [api for api, before, now in states if before != now]
        for api in changed:
            if not api._is_builtin:
                raise PpiError(
                    f'The extension "{api._name}" has changed what it hands on to child '
                    "sessions since this one was created, so a permission gate could be "
                    "missing there. Create a new one."
                )
        for name in tools:
            if name not in active:
                raise PpiError(
                    f'The tool "{name}" of the child session is not active in its parent '
                    "any more. Create a new one."
                )

    def _owners(self) -> dict[str, ExtensionAPI]:
        """The first extension to register a name wins; each other one is told so."""
        owners: dict[str, ExtensionAPI] = {}
        for api in self._loaded:
            for name in list(api._tools):
                if name in owners and owners[name] is not api:
                    self._no_effect(api, name, whose=_described(owners[name]))
                owners.setdefault(name, api)
        return owners

    def flags(self) -> dict[str, FlagInfo]:
        """The first extension to register a name describes it."""
        flags: dict[str, FlagInfo] = {}
        for api in self._loaded:
            for name, flag in api._flags.items():
                flags.setdefault(name, flag)
        return flags

    def set_flags(self, chosen: Flags | FlagChooser) -> None:
        flags = self.flags()
        is_known = isinstance(chosen, Mapping)
        values = chosen if is_known else chosen(list(flags.values()))
        for name, value in values.items():
            if not (flag := flags.get(name)):
                raise PpiError(
                    f"No extension has registered the flag {name!r}. Choose from: "
                    f"{', '.join(flags) or '(none)'}."
                )
            if not isinstance(value, flag.type):
                raise PpiError(
                    f'The flag "{name}" must be of the type {flag.type.__name__}, not '
                    f"{value!r}."
                )
        self.flag_values = dict(values)

    def keep_flags(self, values: Flags) -> None:
        """Set what the user chose before a reload, for the flags that are still there."""
        flags = self.flags()
        self.flag_values = {
            name: value
            for name, value in values.items()
            if name in flags and isinstance(value, flags[name].type)
        }

    def commands(
        self,
    ) -> dict[str, tuple[CommandInfo, CommandHandler, CompletionFunction | None]]:
        """By the name that runs them. Names are made unique as in pi.

        One of a built-in extension is left out if another extension has the name.
        """
        taken = {
            name
            for api in self._loaded
            if not api._is_builtin
            for name in api._commands
        }
        found = [
            (api._name, name, *command)
            for api in self._loaded
            for name, command in list(api._commands.items())
            if not api._is_builtin or name not in taken
        ]
        shared = Counter(name for _, name, *_ in found)
        commands: dict[
            str, tuple[CommandInfo, CommandHandler, CompletionFunction | None]
        ] = {}
        for extension, name, handler, description, completions in found:
            unique = f"{name}:1" if shared[name] > 1 else name
            for number in itertools.count(2):
                if unique not in commands:
                    break
                unique = f"{name}:{number}"
            info = CommandInfo(unique, description, extension)
            commands[unique] = info, handler, completions
        return commands

    async def run_command(self, name: str, arguments: str, ctx: CommandContext) -> None:
        info, handler, _ = self.commands()[name]
        extension = info.extension or ""
        with _audit.acting({"extension": extension, "command": name}):
            try:
                await _call(handler, arguments, owned(ctx, extension))
            except Exception as error:  # noqa: BLE001
                self.report(extension, f"command /{name}", error, is_handler=True)

    async def complete(self, name: str, typed: str) -> dict[str, str]:
        if name not in (commands := self.commands()):
            return {}
        info, _, completions = commands[name]
        if not completions:
            return {}
        extension = info.extension or ""

        async def work() -> dict[str, str]:
            with _audit.acting({"extension": extension, "command": name}):
                try:
                    return _texts_to_offer(await _call(completions, typed))
                except Exception as error:  # noqa: BLE001
                    if name not in self._cannot_complete:
                        self._cannot_complete.add(name)
                        self.report(extension, f"completions of /{name}", error)
                    return {}

        task = self.start(None, work())
        try:
            # Does not wait for a function that goes on although it is cancelled.
            await asyncio.wait([task])
        finally:
            task.cancel()
        return {} if task.cancelled() else task.result()

    def handles(self, event: str) -> bool:
        return bool(self._handlers(event))

    async def _handle[E: Mapping[str, Any], R](
        self,
        api: ExtensionAPI,
        handler: Handler[E, R],
        event: E,
        ctx: ExtensionContext,
        about: Mapping[str, Any] | None = None,
        ask: Callable[[_audit.Actor | None], None] = lambda _: None,
    ) -> R | None:
        """`about` is the event for the audit, if an extension has changed this one.

        `ask` gets the handler, and None once it is done. It does not get that if the
        handler was given up.
        """
        who = _audit.handling(api._name, about or event)
        ask(who)
        with _audit.acting(who):
            try:
                result = await _call(handler, event, owned(ctx, api._name))
            except Exception:
                ask(None)
                raise
        ask(None)
        return result

    def _record(
        self,
        kind: str,
        api: ExtensionAPI,
        event: Mapping[str, Any],
        change: tuple[object, object] | None = None,
        **more: object,
    ) -> None:
        """Record what the handler of an event has done.

        `change` is what the handler got, and what it made of that.

        The event must be ppi's own, and not the copy that the handler got.
        """
        assert self.session
        if change:
            more |= self.session._change(kind, api._name, *change)
        self.session._note(kind, _audit.handling(api._name, event), **more)

    def _failed(
        self, api: ExtensionAPI, event: Mapping[str, Any], error: Exception
    ) -> None:
        # Without its text, which can hold secrets.
        self._record("handler_failed", api, event, error=type(error).__name__)
        self._report(ExtensionError(api._name, event["type"], error))

    async def notify(
        self,
        event: Notice,
        ctx: ExtensionContext,
        is_wanted: Callable[[], bool] = lambda: True,
    ) -> None:
        for api, handler in self._handlers(event["type"]):
            if not is_wanted():
                return
            # shortcut: `message_update` copies the whole answer for each piece of it, send
            # only the piece when long answers get slow.
            try:
                await self._handle(api, handler, json_copy(event), ctx)
            except Exception as error:  # noqa: BLE001
                self._failed(api, event, error)

    # The next ones put what each handler wants into the event at once, so that it counts
    # although a later handler is given up. The caller reads it from there.

    async def input(self, event: InputEvent, ctx: ExtensionContext) -> bool:
        """Returns whether a handler took care of the input, so nothing is sent."""
        for api, handler in self._handlers("input"):
            try:
                decision = _checked(
                    _INPUT, await self._handle(api, handler, json_copy(event), ctx)
                )
                if decision and decision["action"] == "handled":
                    self._record("input_handled", api, event)
                    return True
                if decision and decision["action"] == "transform":
                    if "text" not in decision:
                        raise TypeError('"transform" needs the new "text"')
                    before = {"text": event["text"]}
                    event["text"] = decision["text"]
                    after = {"text": event["text"]}
                    if before != after:
                        self._record("input_rewritten", api, event, (before, after))
            except Exception as error:  # noqa: BLE001
                self._failed(api, event, error)
        return False

    async def before_compact(
        self,
        event: SessionBeforeCompactEvent,
        ctx: ExtensionContext,
        decision: CompactionDecision,
    ) -> None:
        for api, handler in self._handlers("session_before_compact"):
            try:
                result = _checked(
                    _COMPACTION, await self._handle(api, handler, json_copy(event), ctx)
                )
                if result and result.get("cancel"):
                    decision.cancel = True
                    self._record("compaction_cancelled", api, event)
                    return
                if result and "compaction" in result:
                    given = result["compaction"]
                    if not given["summary"].strip():
                        raise ValueError("the summary is empty")
                    first = given["firstKeptEntryId"]
                    if all(entry["id"] != first for entry in event["branchEntries"]):
                        raise ValueError(
                            f"the firstKeptEntryId {first!r} is not in branchEntries"
                        )
                    decision.result = given
                    self._record("summary_replaced", api, event)
                added = result.get("customInstructions", "") if result else ""
                if added.strip():
                    earlier = event.get("customInstructions")
                    event["customInstructions"] = (
                        f"{earlier}\n\n{added}" if earlier else added
                    )
                    assert self.session
                    who = _audit.handling(api._name, event)
                    decision.instructed.append({**who, **self.session._quoted(added)})
            except Exception as error:  # noqa: BLE001
                self._failed(api, event, error)

    async def before_agent_start(
        self,
        event: BeforeAgentStartEvent,
        ctx: ExtensionContext,
        current_prompt: Callable[[], str],
        changes: AgentStartChanges,
    ) -> None:
        for api, handler in self._handlers("before_agent_start"):
            if changes.system_prompt is None:
                # An earlier handler may have changed the active tools.
                event["systemPrompt"] = current_prompt()
            try:
                result = _checked(
                    _START, await self._handle(api, handler, json_copy(event), ctx)
                )
                if result and "message" in result:
                    changes.messages.append(new_message(result["message"]))
                if result and "systemPrompt" in result:
                    before = {"systemPrompt": event["systemPrompt"]}
                    after = {"systemPrompt": result["systemPrompt"]}
                    changes.system_prompt = result["systemPrompt"]
                    event["systemPrompt"] = result["systemPrompt"]
                    if before != after:
                        self._record(
                            "system_prompt_changed", api, event, (before, after)
                        )
            except Exception as error:  # noqa: BLE001
                self._failed(api, event, error)

    async def message_end(
        self,
        event: MessageEnd,
        ctx: ExtensionContext,
        ask: Callable[[_audit.Actor | None], None],
    ) -> None:
        # With the message as it was, because a later handler may replace that again.
        given = event.copy()
        for api, handler in self._handlers("message_end"):
            try:
                result = await self._handle(
                    api, handler, json_copy(event), ctx, given, ask
                )
                if replacement := _checked(_REPLACEMENT, result):
                    message = replacement["message"]
                    for key in ("role", "toolCallId"):
                        if message.get(key) != event["message"].get(key):
                            raise ValueError(f'the new message has another "{key}"')
                    before = event["message"]
                    event["message"] = message
                    if not _audit.is_same(before, message):
                        self._record(
                            "message_replaced",
                            api,
                            given,
                            (before, message),
                            role=message["role"],
                        )
            except Exception as error:  # noqa: BLE001
                self._failed(api, given, error)

    async def context(
        self, event: ContextEvent, ctx: ExtensionContext, *, asking: bool = False
    ) -> None:
        """Let the handlers change the messages of the next request.

        With `asking`, nothing is recorded of what they would change: ppi only wants to
        know how large the request would be, and sends nothing.
        """
        for api, handler in self._handlers("context"):
            try:
                given = json_copy(event)
                result = _checked(
                    _CONTEXT, await self._handle(api, handler, given, ctx)
                )
                messages = result["messages"] if result else given["messages"]
                wanted: list[AgentMessage] = [*_checked(_CONVERSATION, messages)]
                before = event["messages"]
                event["messages"] = wanted
                if not asking and not _audit.is_same(before, wanted):
                    change = {"messages": before}, {"messages": wanted}
                    self._record("context_changed", api, event, change)
            except Exception as error:  # noqa: BLE001
                self._failed(api, event, error)

    async def before_provider_request(
        self, event: BeforeProviderRequestEvent, ctx: ExtensionContext
    ) -> None:
        for api, handler in self._handlers("before_provider_request"):
            try:
                given = json_copy(event)
                result = _checked(
                    _PAYLOAD, await self._handle(api, handler, given, ctx)
                )
                payload = given["payload"] if result is None else result
                payload = _fitting(payload, "The payload")
                before = event["payload"]
                event["payload"] = payload
                if not _audit.is_same(before, payload):
                    self._record("request_changed", api, event, (before, payload))
            except Exception as error:  # noqa: BLE001
                self._failed(api, event, error)

    async def before_call(
        self,
        tool: RegisteredTool,
        call_id: str,
        arguments: dict[str, object],
        ctx: ExtensionContext,
    ) -> tuple[dict[str, object], list[str]]:
        """The arguments to run the tool with, and the extensions that changed them.

        Raises ToolError if it must not run.
        """
        changed_by: list[str] = []
        for api, handler in self._handlers("tool_call"):
            if ctx.signal.cancelled:
                break
            event: ToolCallEvent = {
                "type": "tool_call",
                "toolCallId": call_id,
                "toolName": tool.declaration["name"],
                "input": arguments,
            }
            try:
                given = json_copy(event)
                decision = _checked(
                    _DECISION, await self._handle(api, handler, given, ctx)
                )
                if api._imported and api._imported.refused:
                    # The extension may have gone on without the module.
                    raise api._imported.refused
                blocked = bool(decision and decision["block"])
                if not blocked:
                    # Checked after each handler, so that the next one, which may be a
                    # permission gate, sees what would run without those after it.
                    wanted = tool.check(given["input"])
                    if not _audit.is_same(arguments, wanted):
                        # By default without the input, because this may not be the
                        # last change.
                        self._record(
                            "tool_input_changed", api, event, (arguments, wanted)
                        )
                        if api._name not in changed_by:
                            changed_by.append(api._name)
                    arguments = wanted
            except Exception as error:  # noqa: BLE001
                self._failed(api, event, error)
                self._record("tool_blocked", api, event)
                # Without its text, which can hold secrets.
                raise ToolError(
                    f'The call was blocked, because the extension "{api._name}" failed '
                    f"while it checked the call ({type(error).__name__})."
                ) from error
            if decision and blocked:
                self._record("tool_blocked", api, event)
                raise ToolError(decision.get("reason") or "Tool execution was blocked")
        if ctx.signal.cancelled:
            raise ToolError("Operation aborted")
        return arguments, changed_by

    async def after_call(
        self,
        event: ToolResultEvent,
        ctx: ExtensionContext,
        is_wanted: Callable[[], bool],
        ask: Callable[[_audit.Actor | None], None],
        take: Callable[[ToolResultEvent], None],
    ) -> None:
        """`take` gets the event with what each handler replaced in it."""
        for api, handler in self._handlers("tool_result"):
            if not is_wanted():
                break
            try:
                patch = _checked(
                    _PATCH,
                    await self._handle(api, handler, json_copy(event), ctx, ask=ask),
                )
                if patch:
                    before = event
                    event = {**event, **patch}
                    take(event)
                    if not _audit.is_same(before, event):
                        self._record("tool_result_patched", api, event, (before, event))
            except Exception as error:  # noqa: BLE001
                self._failed(api, event, error)

    def _handlers(self, event: str) -> list[tuple[ExtensionAPI, Handler[Any, Any]]]:
        return [
            (api, handler)
            for api in self._loaded
            for handler in api._handlers.get(event, ())
        ]


def _checked[T](adapter: TypeAdapter[T], value: object) -> T:
    """A copy of the value, with the fields that ppi does not know, such as pi's."""
    try:
        # Strict, because the value is used and not what Pydantic would make of it.
        adapter.validate_python(value, strict=True)
    except ValidationError as error:
        raise TypeError(
            f"it did not return what it should: {'; '.join(problems(error)[:3])}"
        ) from None
    return _fitting(cast(T, value), "What it returns")


def _texts_to_offer(found: object) -> dict[str, str]:
    """What `completions` returned, each text with its description."""
    if found is None:
        return {}
    if isinstance(found, dict):
        parts = [part for pair in found.items() for part in pair]
    else:
        parts = found if isinstance(found, list) else [found]
    for part in parts:
        if not isinstance(part, str) or part is found:
            raise TypeError(
                "it must return a list of texts, or a dict with a description for each "
                f"text, but it gave {part!r:.200}"
            )
    return cast(
        dict[str, str], found if isinstance(found, dict) else dict.fromkeys(parts, "")
    )


def owned[C: ExtensionContext](ctx: C, extension: str) -> C:
    """The context for one extension, so that it is known also in a thread of its own."""

    def compact(
        custom_instructions: str | None = None,
        *,
        on_complete: Callable[[CompactionResult], object] | None = None,
        on_error: Callable[[PpiError], object] | None = None,
    ) -> None:
        with _audit.acting(_audit.acting_for(extension)):
            ctx.compact(custom_instructions, on_complete=on_complete, on_error=on_error)

    return replace(ctx, compact=compact)


async def _call[**P, T](
    function: Callable[P, Awaitable[T] | T], *args: P.args, **kwargs: P.kwargs
) -> T:
    """Like `call`, but raises a cancellation that the function swallowed."""
    task = asyncio.current_task()
    before = task.cancelling() if task else 0
    try:
        return await call(function, *args, **kwargs)
    finally:
        if task and task.cancelling() > before:
            # A bare `except:` is enough for that.
            raise asyncio.CancelledError


def _described(owner: ExtensionAPI | None) -> str:
    return f'the extension "{owner._name}"' if owner else "ppi itself"


def _entry_function(module: ModuleType) -> Extension:
    extension = getattr(module, "extension", None)
    if not callable(extension):
        raise TypeError(
            "it has no function named `extension`. Define one that takes the "
            "ExtensionAPI."
        )
    return extension
