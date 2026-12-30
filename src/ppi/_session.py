import asyncio
import base64
import itertools
import logging
import math
import os
import re
import threading
import time
from collections.abc import (
    AsyncGenerator,
    Callable,
    Coroutine,
    Generator,
    Mapping,
    Sequence,
)
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass, field
from importlib.metadata import EntryPoint, version
from pathlib import Path
from typing import Any, Literal, Self, TypeGuard, cast, get_args

import httpx

from ppi import _audit, _changes, _compaction, _tools
from ppi._compaction import Removed
from ppi._context import (
    HistoryItem,
    Restored,
    conversation,
    history,
    projected,
    request_system_message,
    restore,
    system_change,
)
from ppi._contract import (
    CommandContext,
    ExtensionContext,
    RegisteredTool,
    ToolContext,
    ToolError,
    json_copy,
    to_result,
)
from ppi._contract import call as call_extension
from ppi._diff import difference
from ppi._extensions import (
    AgentStartChanges,
    CommandInfo,
    Extension,
    ExtensionHost,
    FlagChooser,
    Flags,
    Notice,
    owned,
)
from ppi._guidance import Guidance
from ppi._http import ReplyEnd, is_cut_off
from ppi._models import (
    Model,
    Models,
    check_level,
    estimated_tokens,
    image_tokens,
    images_in,
    input_tokens,
    is_known,
    request_size,
    thinking_levels,
    total_usage,
    usable_level,
    with_unique_ids,
)
from ppi._project import Resources, Source, TrustChooser
from ppi._providers import ModelRegistry, request_key, stream, unchanged
from ppi._session_file import ReadonlySession, SessionFile, current_directory
from ppi._signal import CancelSignal
from ppi._types import (
    AgentEvent,
    AgentMessage,
    AgentSettled,
    AssistantMessage,
    AutoRetryEnd,
    BeforeAgentStartEvent,
    BeforeProviderRequestEvent,
    CompactionError,
    CompactionReason,
    CompactionResult,
    Content,
    ContextEvent,
    ContextUsage,
    CustomMessage,
    ExtensionError,
    ImageContent,
    InputEvent,
    MessageEnd,
    MessageStart,
    MessageUpdate,
    ModelNotFoundError,
    PpiError,
    QueuedMessages,
    SessionBusyError,
    SessionClosedError,
    SessionFileError,
    SystemMessage,
    TextContent,
    ThinkingLevel,
    ToolCall,
    ToolExecutionEnd,
    ToolExecutionStart,
    ToolExecutionUpdate,
    ToolResult,
    ToolResultEvent,
    ToolResultMessage,
    Usage,
    UsageRecord,
    UserMessage,
    describe,
)
from ppi._ui import ExtensionUI, UserInterface

type Listener = Callable[[AgentEvent], None]
type Request = Callable[
    [SystemMessage, list[AgentMessage]],
    AsyncGenerator[MessageStart | MessageUpdate | ReplyEnd],
]
"""Sends a conversation to the model, and streams the answer."""
type _ToolExecutionEvent = ToolExecutionStart | ToolExecutionUpdate | ToolExecutionEnd

MAX_RETRIES = 3
"""How often a request is sent again if the provider fails only for now, as in pi.

This is the default: `retry.maxRetries` in the settings changes it.
"""

# shortcut: as in pi by default, a retry-after header is not read, honour it when limits
# that last longer than the 14 seconds of all waits turn out to be common.
RETRY_SECONDS = 2.0
"""How long to wait before the first retry. Each later wait is twice as long.

This is the default: `retry.baseDelayMs` in the settings changes it.
"""

MAX_AGENT_DELAY_MS = 60_000
"""No wait before a retry is longer, whatever `baseDelayMs` and the attempt say.

This is the default: the setting `retry.maxAgentDelayMs` changes it.
"""

_EMPTY_ANSWER = "ppi.empty_answer"
"""The `customType` of the message below."""
_EMPTY_ANSWER_TEXT = (
    "Your last answer arrived with neither text nor a tool call, so nothing came of it. "
    "It may have been cut off while you were thinking, or a tool call in it was lost. "
    "Think less at once, and act in smaller steps. The server may also end your answer "
    'where you write the word DONE in square brackets right after "data: ", even in your '
    "thinking. So do not spell that text out or quote it. Where you need it, let a "
    'command join the pieces "data: [DO" and "NE]".'
)
"""For the model, because the same request alone would often fail the same way.

It does not have the text itself, because the model would repeat it while it thinks.
"""

GRACE_SECONDS = 2.0
"""How long tools may take to clean up and return once the run is cancelled."""

HURRY_SECONDS = 0.1
"""How long they get when the prompt is cancelled a second time."""

CHANGE_SECONDS = 5.0
"""How much longer a change to a file may take that has begun and cannot be stopped."""

CLOSE_SECONDS = GRACE_SECONDS + 1.0
"""How much longer still a child session may take to end, with its `session_shutdown`."""

CONNECT_SECONDS = 10.0
"""How long a connection to a provider may take, whatever `httpIdleTimeoutMs` says."""

WRITE_SECONDS = 600.0
"""How long sending the request, and a place in the pool, may take, as before."""


def http_timeout(idle: float | None) -> httpx.Timeout:
    """The timeouts of a request: ten seconds to connect, and `idle` without any byte.

    `None` turns the idle timeout off, as `0` and `"disabled"` do in pi.
    """
    return httpx.Timeout(WRITE_SECONDS, connect=CONNECT_SECONDS, read=idle)


_RELOADING = "The session is reloading its extensions. Wait until that is over."
_BROKEN = (
    "The session has no extensions now, and one of them may be a permission gate. So it "
    "sends nothing to the model until a reload succeeds. Fix the cause and reload."
)
MIME = re.compile(r"image/(png|jpeg|gif|webp)")
"""What an `ImageContent` may have, as `ppi._types` says. Providers refuse the rest."""


def _log_error(error: ExtensionError) -> None:
    logging.getLogger("ppi").error("%s", error, exc_info=error.__cause__)


async def create_agent_session(
    *,
    model: str | None = None,
    settings: Mapping[str, object] | None = None,
    persist: bool = True,
    session_file: str | os.PathLike[str] | None = None,
    extensions: Sequence[Extension | str | os.PathLike[str] | EntryPoint] = (),
    on_extension_error: Callable[[ExtensionError], None] = _log_error,
    tools: Sequence[str] | None = None,
    thinking_level: ThinkingLevel | None = None,
    append_system_prompt: str = "",
    on_event: Listener | None = None,
    ui: UserInterface | None = None,
    flags: Flags | FlagChooser | None = None,
    discover: bool = False,
    trust_project: bool | TrustChooser = False,
    packages: Sequence[str] = (),
    replaces: "AgentSession | None" = None,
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
    that defines one named `extension`, or an entry point that names one. They load in
    the given order. One that fails is left out, and the session works without it.
    `on_extension_error` is told about that, and about every later failure. If it raises,
    creating the session or the prompt fails with that exception. By default the error is
    logged. `model` and the default can be a model of a provider that one registers.
    "builtin:NAME" turns on a built-in extension, as `extensions` in the settings does. It
    loads after all others, and an unknown name raises a PpiError.

    With `tools`, the model can only ever use the tools with these names, whatever
    extensions turn on. Each must exist once the extensions have started. An empty list
    allows none. Like `append_system_prompt`, this is not remembered when the session is
    continued later.

    `thinking_level` is "medium" by default, or what the continued session used last. The
    `thinking_level` of the session tells which one the model really gets: the next higher
    one if it does not have this one. A model that ppi does not know is asked to think only
    if you choose a level.

    `on_event` subscribes before the extensions start. See `AgentSession.subscribe`.

    `ui` shows what extensions tell the user, and answers what they ask. Without it, all
    their dialogs return None at once. It gets one dialog at a time. When the run or the
    session ends meanwhile, the task that shows the dialog is cancelled.

    `flags` holds the values of flags that extensions have registered, by name. If you do
    not know them yet, pass a function: it gets a list of `FlagInfo` once the extensions
    have loaded, and returns the values.

    With `discover`, the extensions in `~/.ppi/extensions` load after those in
    `extensions`, and without `settings` the user's settings file is read. The model is
    told of the skills in `~/.ppi/skills` and `~/.agents/skills`, and gets the
    instructions in the `AGENTS.md` or `CLAUDE.md` of `~/.ppi`, the directory of the
    session and all above it. The prompt templates in `~/.ppi/prompts` become commands.
    `warnings` of the session tells which of these files cannot be used.
    A project can have all of them too, in its own `.ppi` and `.agents`, but these files
    can run any code, send your keys anywhere and mislead the model. So, except for
    instructions, they are only used with `trust_project`: its extensions load before
    those of the user, and its settings, skills and templates win. `trust_project` can be a function, which may be
    async. If the project has something to load, it gets a `ProjectInfo` and returns
    whether the user approves. Only True is a yes. A reload calls it again.
    `load_project_trust` and `save_project_trust` remember what the user decided.

    `packages` are the names of packages in the environment of this program. Their
    extensions load after all others but the built-in ones, and their skills and prompt templates count last,
    also without `discover`. `find_packages` names those that are installed. A PpiError is
    raised if one is missing. The packages of the `ppi` command are not in there.

    `replaces` is the session that the user leaves for this one, which must be idle. It
    is closed once this one has loaded, and right before the extensions of this one
    start. They get `session_shutdown` and `session_start` with the reason "resume" if
    there is a `session_file`, and otherwise "new". A new session works in the directory
    of the old one, with its model and thinking level, unless you choose others. Without
    `flags`, those of the old one stay. All other options are only what you pass. If this
    raises, look at `is_closed` of the old session: unless it is, you can go on in it.
    """
    if isinstance(packages, str):
        raise TypeError("packages must be a list of names, not one string")
    reason: _Reason = "startup"
    cwd = replaces._cwd if replaces else current_directory()
    if replaces:
        reason = "new" if session_file is None else "resume"
    if replaces and session_file is None:
        model = model or f"{replaces.model.provider}/{replaces.model.id}"
        # Otherwise the level is what the server decided, and not a choice.
        if replaces._is_level_chosen or replaces.model.is_known:
            thinking_level = thinking_level or replaces._wanted_level
    options = _Options(tools, thinking_level, append_system_prompt, on_event, ui)
    restored = None
    if session_file is None:
        file = SessionFile.new(cwd, persist=persist)
    elif persist:
        file, entries = SessionFile.open(session_file)
    else:
        raise PpiError("A session that continues a file is saved: use persist=True.")
    try:
        if session_file is not None:
            restored = restore(entries, file.branch)
        resources = Resources(
            file.cwd, settings, extensions, packages, discover, trust_project
        )
        return await _started(
            await _loaded(
                *(file, resources, on_extension_error, options, flags, model),
                restored,
                replaces,
                reason,
            ),
            reason,
        )
    except BaseException:
        file.close()
        raise


async def _loaded(
    file: SessionFile,
    resources: Resources,
    report: Callable[[ExtensionError], None],
    options: "_Options",
    flags: Flags | FlagChooser | None,
    model: str | None,
    restored: Restored | None = None,
    replaces: "AgentSession | None" = None,
    reason: "_Reason" = "startup",
) -> "AgentSession":
    models, found = await resources.find()
    host = ExtensionHost(
        report, file.cwd, models, options.handed, options.child_options
    )
    try:
        await host.load_all(found)
        if replaces and flags is None:
            host.keep_flags(replaces._flag_values)
        else:
            host.set_flags(flags or {})
        # Only now, because it may be a model of an extension.
        chosen = _chosen_model(models, model, restored)
        if replaces and reason != "startup":
            try:
                await replaces._close(reason)
            except Exception as error:  # noqa: BLE001, it is closed all the same
                logging.getLogger("ppi").error("The last session: %s", error)
    except BaseException:
        await host.close(HURRY_SECONDS)
        raise
    return AgentSession(
        chosen, models, file.cwd, file, host, resources, options, restored
    )


def _chosen_model(models: Models, name: str | None, restored: Restored | None) -> Model:
    if name is not None:
        return models.find(name)
    if not (restored and restored.model):
        return models.default()
    try:
        return models.find(restored.model)
    except ModelNotFoundError as error:
        raise ModelNotFoundError(
            f"The session cannot go on with its own model. {error} Or choose another "
            "model for the session: use --model, or model= in the SDK."
        ) from None


async def _started(
    session: "AgentSession", reason: "_Reason" = "startup"
) -> "AgentSession":
    try:
        await session._start(reason)
        await session._go_on([])
    except BaseException:
        with suppress(Exception):
            async with asyncio.timeout(HURRY_SECONDS if session._hurry else None):
                await session.close()
        raise
    return session


type _Delivery = Literal["steer", "followUp"]
type _Reason = Literal["startup", "new", "resume"]


@dataclass
class _Queued:
    """A message that waits until the agent gets to it."""

    message: UserMessage | CustomMessage
    behavior: _Delivery | None = None
    extension: str | None = None
    """The one that sent it, if it was not the user."""
    sent_by: _audit.Actor | None = None
    """For the audit, if an extension sent it as a message of the user."""
    is_seen: bool = False
    """Whether the `input` handlers are done with it."""
    typed: list[Content] | None = None
    """What called the skill or prompt template that is in the message now."""


@dataclass
class _Options:
    """What `create_agent_session` passes on."""

    tools: Sequence[str] | None
    thinking_level: ThinkingLevel | None
    append_system_prompt: str
    on_event: Listener | None
    ui: UserInterface | None
    check_child: "Callable[[AgentSession], None] | None" = None
    """For a child session. It raises if the extensions of that do less than its parent's."""
    handed: Sequence[object] = ()
    """For a child session. See `ExtensionHost.handed`."""
    child_options: Mapping[str, object] = field(default_factory=dict)
    """For a child session. See `ExtensionHost.child_options`."""

    def __post_init__(self) -> None:
        check_level(self.thinking_level)
        if isinstance(self.tools, str):
            raise TypeError("tools must be a list of names, not one string")


class AgentSession:
    """One conversation. Get one from `create_agent_session`, and close it after use."""

    def __init__(
        self,
        model: Model,
        models: Models,
        cwd: str,
        file: SessionFile,
        extensions: ExtensionHost,
        resources: Resources,
        options: _Options,
        restored: Restored | None = None,
    ) -> None:
        restored = restored or Restored()
        self._model = model
        self._models = models
        self._key = ""
        self._cwd = cwd
        self._file = file
        if restored.model != f"{model.provider}/{model.id}":
            file.append(
                "model_change",
                save=False,
                provider=model.provider,
                modelId=model.id,
            )
        level = options.thinking_level
        # For an unknown model, "off" means that the server decided, and not the user.
        is_choice = restored.thinking_level != "off" or is_known(restored.model or "")
        if (
            not level
            and is_choice
            and restored.thinking_level in get_args(ThinkingLevel)
        ):
            level = cast(ThinkingLevel, restored.thinking_level)
            is_same = restored.model == f"{model.provider}/{model.id}"
            self._is_level_chosen = is_same
        else:
            self._is_level_chosen = level is not None
        self._wanted_level: ThinkingLevel = level or "medium"
        self._level = usable_level(
            model, self._wanted_level, is_chosen=self._is_level_chosen
        )
        if restored.thinking_level != self._level:
            file.append("thinking_level_change", save=False, thinkingLevel=self._level)
        self._append_system_prompt = options.append_system_prompt
        self._extensions = extensions
        extensions.session = self
        self._flag_values = extensions.flag_values
        """What the user chose, also for a flag that is gone since a reload."""
        self._resources = resources
        self._check_child = options.check_child
        self._is_child = options.check_child is not None
        self._is_of_extension = False
        """Whether an extension created it, as a child session."""
        self._children: list[AgentSession] = []
        """The child sessions that may still be open."""
        self._creations: dict[asyncio.Task[AgentSession], AgentSession | None] = {}
        """Those that are only being created, without a session while extensions load."""
        self._reloading: asyncio.Task[None] | None = None
        self._is_broken = False
        """Whether the last reload failed, so that there may be no permission gate."""
        self._statuses: set[str] = set()
        """The keys of the status texts of extensions."""
        self._tools: dict[str, RegisteredTool] = {}
        """Those that the model was told about."""
        self._allowed = None if options.tools is None else frozenset(options.tools)
        self._inactive: set[str] = set()
        self._known_changes = _audit.KnownChanges()
        self._messages = restored.messages
        self._usage = restored.usage
        self._removed: dict[str, Removed] = {}
        """What `context` handlers took out of the request that gave the answer of an entry,
        its text and its images apart. Only of this process: of a session that was
        continued, it is not known."""
        self._steering: list[_Queued] = []
        self._follow_up: list[_Queued] = []
        self._taken: list[_Queued] = []
        """Out of a queue, but not saved yet."""
        self._first: _Queued | None = None
        """What the present run began with. It was in no queue, or is in `_taken` too."""
        self._next_prompt: list[CustomMessage] = []
        self._after_turn: list[CustomMessage] = []
        self._forced_prompt: str | None = None
        """What extensions send instead of the system prompt, until the agent settles."""
        self._listeners = [options.on_event] if options.on_event else []
        self._run: asyncio.Task[None] | None = None
        self._run_messages: list[AgentMessage] = []
        """What the present run has added, also if it has been summarized since."""
        self._is_starting = True
        """Whether the extensions are being started, now or by a reload."""
        self._start_over = asyncio.Event()
        """Set once the extensions have started, or never will."""
        self._compactions: set[asyncio.Task[None]] = set()
        """What extensions asked for."""
        self._has_recovered = False
        """Whether the conversation was compacted because the last request did not fit."""
        self._has_failed_to_compact = False
        """Whether a summary failed since the last prompt."""
        self._is_outage = False
        self._retries = 0
        """How often the last request was sent again."""
        self._repeats: dict[str, object] | None = None
        """Why the next request is one that is sent again."""
        self._is_active = False
        """Whether the agent works, and will still look at the queues."""
        self._ending: asyncio.Task[None] | None = None
        self._signal = self._first_signal = CancelSignal()
        """The first one belongs to `session_start`, whose contexts live until the end."""
        self._hurry = False
        self._supervisor = _Supervisor(self._signal, lambda: self._hurry)
        self._closed = False
        self._ui = options.ui
        self._dialog = asyncio.Lock()
        """Held while a dialog is open."""
        self._commands: dict[asyncio.Task[None], CancelSignal] = {}
        """Those of extensions that run now, each with its signal."""
        # As in pi: ten seconds to connect, and `httpIdleTimeoutMs` without any byte.
        # A model may think for minutes without sending anything, so raise it for one.
        self._client = httpx.AsyncClient(timeout=http_timeout(models.idle_seconds))

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    @property
    def model(self) -> Model:
        """The model that the next turn uses.

        If its `cost` is None, its prices are not known and zero is recorded. If
        its `context_window` is None, the conversation is only compacted when the provider
        refuses it. Warn your users about both, also after `set_model`.
        """
        return self._model

    @property
    def known_models(self) -> list[Model]:
        """The models that are built in, in the settings or from an extension.

        A reload can change them. `set_model` also accepts others of their providers. It
        refuses a model whose `key_variable` names an environment variable that is not set.
        """
        return self._models.known()

    @property
    def thinking_level(self) -> ThinkingLevel:
        """How much the model is asked to think. It can change with `set_model`.

        If ppi does not know the model, "off" leaves that to the server.
        """
        return self._level

    @property
    def thinking_levels(self) -> tuple[ThinkingLevel, ...]:
        """The thinking levels that the present model takes, from "off" to "max".

        These are the ones to offer a user, as `/thinking` does. A model that cannot be
        asked to think only takes "off". It can change with `set_model`.
        """
        return thinking_levels(self._model)

    @property
    def header(self) -> dict[str, object]:
        """What identifies the session, with its `id` and `cwd`: the first line of its file.

        A session that is not saved has one as well.
        """
        return dict(self._file.header)

    @property
    def usage(self) -> Usage:
        """Tokens and cost of the whole session, in USD, with all that its file holds."""
        return total_usage([self._usage])

    @property
    def context_usage(self) -> ContextUsage:
        """How much of the model's context window the conversation takes now.

        Unlike `usage`, it leaves out what sub-agents and summaries have used.
        """
        tokens = input_tokens(self._messages) if self._messages else None
        window = self._model.context_window
        return {
            "tokens": tokens,
            "contextWindow": window,
            "percent": tokens / window * 100 if tokens is not None and window else None,
        }

    @property
    def name(self) -> str | None:
        """What the user calls the session."""
        return self._file.name

    def set_name(self, name: str) -> None:
        """Name the session, to find it later. An empty name takes the name away.

        In a new session, the name is saved together with the first message.
        """
        if self._closed:
            raise SessionClosedError(
                "This session is closed. Open it again to give it a name."
            )
        name = re.sub(r"[\r\n]+", " ", name).strip()
        self._file.append("session_info", save=self._file.exists, name=name)
        self._file.name = name or None

    @property
    def messages(self) -> list[AgentMessage]:
        """The conversation. As in pi, it lacks failed answers that were retried."""
        return list(self._messages)

    def get_branch(self) -> list[dict[str, Any]]:
        """Copies of the entries that lead to the present, oldest first.

        They are as in the session file, also those that are not saved yet, and those of a
        session that is never saved. With `auditChanges`, the entries of the audit have
        their `change`, which can hold what an extension took out. It is left out, as in
        `ctx.session.get_branch()`, if an extension created this session with
        `ExtensionAPI.create_child_session`.
        """
        if self._is_of_extension:
            return ReadonlySession(self._file).get_branch()
        return json_copy(self._file.branch)

    @property
    def history(self) -> list[HistoryItem]:
        """`messages`, each with what the audit tells about it.

        A user interface needs it to show who sent a message, and what really ran.
        """
        return history(self._file.branch, self._messages)

    @property
    def session_file(self) -> Path | None:
        """Where the session is saved, or None if it is not.

        The file exists once the first prompt has been sent.
        """
        return self._file.path if self._file.persist else None

    @property
    def lost_lines(self) -> int:
        """How many lines at the end of the file could not be read when it was opened.

        They stay in the file, but the conversation goes on without them, so warn your
        users. Half a line at the very end is not counted: a crash can leave one.
        """
        return self._file.lost_lines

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

        An exception in a listener ends the prompt and is raised from it. What extensions
        do in `session_start` happens before that: to hear of it too, pass `on_event` to
        `create_agent_session`.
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
        images: Sequence[ImageContent] = (),
        streaming_behavior: Literal["steer", "followUp"] | None = None,
    ) -> None:
        """Send a message and return once the agent has settled.

        `images` are sent with the text, in their order, as the images of the user's
        message. A model without `"image"` in its `input` gets a note in their place,
        and the session keeps them for a model that reads them. Each must be an
        `ImageContent` whose `data` is base64 and not empty; otherwise a TypeError or
        ValueError says which image is wrong, before anything is sent or saved. What a
        provider refuses, such as an image that is too large, is its error. With a text
        that runs a command of an extension this raises ValueError: a command has no
        images.

        If it is still working, this raises SessionBusyError, unless `streaming_behavior`
        says how to queue the message: then it does that and returns at once, and the
        images wait with the text.

        As in pi, a provider failure is not raised: the last message then has the
        stopReason "error" and an errorMessage. If it may be over soon, or the answer has
        neither text nor a tool call, the request is first sent again, up to three times.
        Subscribers get "auto_retry_start" before each wait. A message that cannot be
        saved raises SessionFileError, and is then not part of the conversation. If it
        was queued, it is in the queue again.

        Cancelling the task that awaits this stops the run like `abort()`, and only then
        raises CancelledError. Cancelling it again cuts the time for tools short.

        As in pi, a text such as "/name and arguments" runs that command of an extension
        instead, also while the agent works, and returns once the command has. A command
        can start the agent: `wait_for_idle()` then waits for it. What goes wrong in it is
        reported to `on_extension_error`.

        If no extension has such a command, "/skill:name" sends the text of that skill,
        and "/name" that of a prompt template, with the arguments filled in. This also
        works for messages that are queued. Any other text is a message as it is.
        """
        if self._closed:
            raise SessionClosedError(
                "This session is closed. Create a new one to send a prompt."
            )
        blocks = _checked_images(images)
        if name := self._command(text):
            if blocks:
                raise ValueError(
                    f"The command /{name} cannot take images. Send them with a message "
                    "instead."
                )
            if self._is_starting:
                raise SessionBusyError(_RELOADING)
            await self._run_command(name, text.partition(" ")[2])
            return
        if self._is_running or self._is_starting:
            if not streaming_behavior:
                raise SessionBusyError(
                    _RELOADING
                    if self._is_starting
                    else "The session is still answering another prompt. Wait for that one "
                    "first, or pass streaming_behavior to queue this one."
                )
            self._enqueue(_Queued(_user_message(text, blocks), streaming_behavior))
            return
        first = _Queued(_user_message(text, blocks))
        await self._finish(self._begin(lambda: self._work(first)))

    async def compact(self, custom_instructions: str | None = None) -> CompactionResult:
        """Replace the older part of the conversation with a summary by the model.

        About 20,000 tokens at the end are kept word for word, and the file keeps
        everything. `custom_instructions` tell the model what matters in the summary.
        Long conversations are compacted without this too, before they fill the context.

        As in pi, this first stops a running prompt like `abort()`. Subscribers get
        "compaction_start" and "compaction_end", also if there is nothing to summarize.
        Then, and if the summary fails, or `abort()` or an extension cancels it, this
        raises CompactionError, and the conversation stays as it is. Cancelling the task that
        awaits this stops it too.

        Messages that are queued during the compaction are sent after it, and then this
        returns once the agent has settled. Those from before wait for the next prompt.

        Do not await this in a tool or a handler, which have `ctx.compact()`.
        """
        who = self._outsider()
        requested = self._requested(who, custom_instructions) if who else None
        return await self._compact_for(who, custom_instructions, requested)

    def _requested(
        self, who: _audit.Actor, instructions: str | None
    ) -> dict[str, object]:
        """What to record of an extension that asks for a compaction, if there is one."""
        if not instructions:
            return {**who}
        return {**who, **self._quoted(instructions)}

    def _quoted(self, instructions: str) -> dict[str, object]:
        """The instructions that an extension gave for a summary, if they may be saved.

        They may quote what another handler takes out of the conversation, as for
        `compaction_requested`.
        """
        if _audit.may_quote(can_redact_results=self._can_redact_results()):
            return {"instructions": instructions}
        return {"isTextOmitted": True}

    async def _compact_for(
        self,
        who: _audit.Actor,
        instructions: str | None,
        requested: dict[str, object] | None,
    ) -> CompactionResult:
        """`requested` is what to record. Nothing if the user or an application asks."""
        while True:
            if self._closed:
                raise SessionClosedError(
                    "This session is closed. Open it again to compact it."
                )
            if not (self._run and self._is_running):
                break
            with _audit.acting(who):
                self._stop()
            await asyncio.wait([self._run])
        done: list[CompactionResult] = []
        await self._finish(
            self._begin(lambda: self._compact_alone(instructions, requested, done))
        )
        if not done:
            raise CompactionError("The compaction was cancelled.")
        return done[0]

    async def _finish(self, run: asyncio.Task[None]) -> None:
        """Wait for the run. Cancelling this stops it, and waits for its end."""
        signal = self._signal
        cancelled = None
        while not run.done():
            try:
                await asyncio.wait([run])
            except asyncio.CancelledError as error:
                if cancelled:
                    self._hurry = True
                    run.cancel()
                else:
                    self._tell_of_interrupt()
                cancelled = error
                self._stop_from_outside()
        failure = None if run.cancelled() else run.exception()
        if cancelled:
            raise cancelled from failure
        if failure and not (self._closed and isinstance(failure, CompactionError)):
            raise failure
        if self._closed and signal.cancelled:
            raise SessionClosedError("The session was closed during the prompt.")

    async def steer(self, text: str) -> None:
        """Queue a message that the model gets before its next answer.

        That is after the tools of the current one have run. As in pi, it gets one such
        message at a time. If no prompt runs, the message is sent along with the next one.
        """
        self._refuse_command(text)
        self._enqueue(_Queued(_user_message(text), "steer"))

    async def follow_up(self, text: str) -> None:
        """Queue a message that is sent once the agent would otherwise stop.

        Messages from `steer` go first. If no prompt runs, it waits for the next one.
        """
        self._refuse_command(text)
        self._enqueue(_Queued(_user_message(text), "followUp"))

    @property
    def extensions(self) -> list[str]:
        """The names of the extensions that have loaded, in that order.

        As in `ExtensionError`, it is the path for one from a file.
        """
        return self._extensions.names()

    @property
    def commands(self) -> list[CommandInfo]:
        """The slash commands of extensions, skills and prompt templates.

        `prompt` runs them. Those of extensions win over others of the same name.
        """
        commands = {
            name: info for name, (info, *_) in self._extensions.commands().items()
        }
        for name, description, resource in self._resources.guidance.commands():
            commands.setdefault(name, CommandInfo(name, description, None, resource))
        return list(commands.values())

    async def complete_command(self, name: str, typed: str) -> dict[str, str]:
        """What the extension of a command offers to follow its name, with descriptions.

        `typed` is what follows it now, and each text would replace all of that. Cancel
        this once the user types on. Without `completions`, and if they fail, it is empty.
        `on_extension_error` is told of the first failure of each command.
        """
        return await self._extensions.complete(name, typed)

    @property
    def warnings(self) -> list[str]:
        """Which instructions, skills and prompt templates were left out, and why.

        Also each setting whose name is nearly that of a known one. This is as of the last start or reload, so warn your users after both. A child
        session has none, because its parent has told them.
        """
        if self._is_child:
            return []
        # A path can have line breaks, which must not look like a warning of their own.
        return [
            text.replace("\r", r"\r").replace("\n", r"\n")
            for text in (
                *self._resources.misspelled,
                *self._resources.guidance.warnings,
            )
        ]

    def _command(self, text: str) -> str | None:
        """The name of the command that the text runs."""
        name = text.partition(" ")[0]
        is_command = name[:1] == "/" and name[1:] in self._extensions.commands()
        return name[1:] if is_command else None

    def _refuse_command(self, text: str) -> None:
        if name := self._command(text):
            raise PpiError(
                f"The command /{name} cannot be queued. Use prompt(), which runs it at "
                "once."
            )

    async def _run_command(self, name: str, arguments: str) -> None:
        signal = CancelSignal()
        is_hurried = False
        supervisor = _Supervisor(
            signal, lambda: is_hurried or self._hurry, stopping=self._stopping
        )
        ctx = CommandContext(
            **vars(self._context(signal)), reload=lambda: self._reload_for(signal)
        )
        # Its own task, so that the end of the session can stop it.
        work = asyncio.create_task(
            supervisor.finish(self._extensions.run_command(name, arguments, ctx))
        )
        self._commands[work] = signal
        work.add_done_callback(self._commands.pop)
        cancelled = None
        while not work.done():
            try:
                await asyncio.wait([work])
            except asyncio.CancelledError as error:
                is_hurried = cancelled is not None
                cancelled = error
                work.cancel()
        signal._end()
        if cancelled:
            raise cancelled
        supervisor.check()
        if self._closed and signal.cancelled:
            raise SessionClosedError("The session was closed during the command.")

    def get_steering_messages(self) -> list[str]:
        """The messages from `steer` that have not been sent yet.

        Those that extensions sent with `send_user_message` are there too.
        """
        return _texts(self._steering)

    def get_follow_up_messages(self) -> list[str]:
        """The same for the messages from `follow_up`."""
        return _texts(self._follow_up)

    def get_queue(self) -> tuple[list[HistoryItem], list[HistoryItem]]:
        """The messages of both, each with the extension that sent it."""
        steering, follow_up = (
            [
                HistoryItem(queued.message, queued.extension)
                for queued in queue
                if queued.message["role"] == "user"
            ]
            for queue in (self._steering, self._follow_up)
        )
        return steering, follow_up

    def clear_queue(self) -> QueuedMessages:
        """Take back the user's messages that have not been sent yet, and return them.

        A user interface can give them back to the user, for example before it aborts.
        What extensions have sent stays, and only they can take it back. Only the texts
        are returned: images that came with a message are gone, so send them again with
        `prompt` if they matter.
        """
        mine = [
            [queued for queued in queue if queued.extension is None]
            for queue in (self._steering, self._follow_up)
        ]
        self._drop(lambda queued: queued.extension is None)
        self._emit_queue()
        return {"steering": _texts(mine[0]), "followUp": _texts(mine[1])}

    def _drop(self, is_unwanted: Callable[[_Queued], bool]) -> bool:
        """Returns whether there was any."""
        found = False
        for queue in (self._steering, self._follow_up):
            left = [queued for queued in queue if not is_unwanted(queued)]
            found |= len(left) < len(queue)
            queue[:] = left
        return found

    def _clear_queue_of(self, extension: str) -> bool:
        """For `ExtensionAPI.clear_queue`."""
        found = self._drop(lambda queued: queued.extension == extension)
        if found:
            self._emit_queue()
        return found

    async def abort(self) -> None:
        """Stop a running prompt, and return once the agent has settled.

        Tools get two seconds to clean up and return, and a change to a file that has
        begun gets five more. As in pi, the prompt then returns normally, and the last
        message has the stopReason "aborted".

        As in pi, queued messages stay queued and are sent with the next prompt. Call
        `clear_queue()` first if the user should decide about theirs. Closing drops all.

        Extensions get `interrupt`, also if no prompt runs, so that they stop what they do
        in the background. This waits up to two seconds for that.

        Do not await this in a tool or a handler: it would wait for itself.
        """
        told = self._tell_of_interrupt()
        self._stop_from_outside()
        if self._run:
            await asyncio.wait([self._run])
        if told:
            await asyncio.wait([told], timeout=GRACE_SECONDS)

    def _tell_of_interrupt(self) -> asyncio.Task[None] | None:
        """Not part of the run, which ends now, or there may be none."""
        if self._closed or not self._extensions.handles("interrupt"):
            return None
        return self._extensions.start(
            None, self._extensions.notify({"type": "interrupt"}, self._context())
        )

    @property
    def has_running_children(self) -> bool:
        """Whether a child session works, also if no prompt runs here.

        Such as that of a sub-agent in the background, which `abort()` stops.
        """
        return any(child._is_running for child in self._children) or bool(
            self._creations
        )

    @property
    def is_idle(self) -> bool:
        """Whether no prompt, compaction or reload runs, so that you can send a prompt.

        An extension can start one too, already while the session is created.
        """
        return not self._work_left()

    async def wait_for_idle(self) -> None:
        """Return once no prompt, compaction or reload runs. Cancelling this stops none.

        Do not await this in a tool or a handler: it would wait for itself.
        """
        while work := self._work_left():
            await asyncio.wait(work)

    def _work_left(self) -> list[asyncio.Task[None]]:
        """The run or reload, and the compactions that extensions asked for."""
        tasks = (self._run, self._reloading, *self._compactions)
        return [task for task in tasks if task and not task.done()]

    def set_model(self, name: str) -> None:
        """Switch to another model, named as in `create_agent_session`.

        As in pi, this is recorded at once, and a running prompt uses the new model from
        its next turn on.
        """
        self._set_model(name, self._outsider())

    def _set_model(self, name: str, who: _audit.Actor) -> None:
        """`who` is recorded, if it is an extension or the parent."""
        if self._closed:
            raise SessionClosedError(
                "This session is closed. Create a new one to choose a model."
            )
        model = self._models.find(name)
        key = request_key(model)
        with self._file.together():
            if who:
                self._save_note("model_changed", who, save=False)
            self._file.append(
                "model_change",
                save=self._file.exists,
                provider=model.provider,
                modelId=model.id,
            )
        self._use(model, key)

    def _use(self, model: Model, key: str) -> None:
        self._model, self._key = model, key
        level = usable_level(model, self._wanted_level, is_chosen=self._is_level_chosen)
        if level != self._level:
            self._file.append(
                "thinking_level_change", save=self._file.exists, thinkingLevel=level
            )
        self._level = level

    def set_thinking_level(self, level: ThinkingLevel) -> None:
        """Choose how much the model is asked to think, from the next request on.

        As in pi, this is recorded at once, and a running prompt keeps its level. If the
        model does not have the level, it gets the one that `--thinking` would give it,
        and what was chosen counts again after a switch to a model that has it.
        """
        self._set_thinking_level(level, self._outsider())

    def _set_thinking_level(self, level: ThinkingLevel, who: _audit.Actor) -> None:
        """`who` is recorded, if it is an extension or the parent."""
        check_level(level)
        if self._closed:
            raise SessionClosedError(
                "This session is closed. Create a new one to choose a level."
            )
        # The choice is kept even if this model lacks it, for a later one that has it.
        self._wanted_level = level
        self._is_level_chosen = True
        effective = usable_level(self._model, level, is_chosen=True)
        # As in pi, nothing is recorded if the level that the model gets stays the same.
        if effective == self._level:
            return
        with self._file.together():
            if who:
                self._save_note("thinking_level_changed", who, save=False)
            self._file.append(
                "thinking_level_change",
                save=self._file.exists,
                thinkingLevel=effective,
            )
        self._level = effective

    def _renew_model(self) -> None:
        """Take over what an extension changed about the provider of the model."""
        if not self._is_running:
            self._use(self._models.renewed(self._model), "")

    async def reload(self) -> None:
        """Load the settings and the extensions again, to pick up what was edited.

        So are the instructions, skills and prompt templates of a session that discovers
        them. With its next message, the model is told what has changed.

        The extensions get `session_shutdown` and all that they registered is gone. Then
        they load as new instances, also those that are functions, and get
        `session_start`, both with the reason "reload". The code of packages and other
        installed modules stays as it was. The conversation, the model, the values of
        flags and the tools that were turned off stay.

        Raises a SessionBusyError during a prompt, a compaction or a command. If the
        settings cannot be used, this raises too, and nothing has changed.

        `on_extension_error` is told about an extension that does not load any more. As
        when the session is created, the session works without it, unless that function
        raises. Then, and if the reload is cancelled, the session has no extensions, and
        refuses all prompts until a later reload succeeds: one of them may be the
        permission gate that the user relies on.

        Do not await this in a tool or a handler. A command has `ctx.reload()`.
        """
        await self._reload_for(None)

    async def _reload_for(self, command: CancelSignal | None) -> None:
        """`command` is the signal of the command that asks for it, and may go on."""
        if self._closed:
            raise SessionClosedError(
                "This session is closed. Open it again to load its extensions."
            )
        if self._reloading and not self._reloading.done():
            raise SessionBusyError(_RELOADING)
        others = [signal for signal in self._commands.values() if signal is not command]
        if self._work_left() or others:
            what = "command" if others else "prompt or compaction"
            raise SessionBusyError(
                f"A {what} is still running. Wait for its end before you reload, or "
                "stop it."
            )
        self._is_starting = True
        # Its own task, so that the end of the session can stop it.
        work = self._reloading = asyncio.create_task(self._reload())
        cancelled = None
        while not work.done():
            try:
                await asyncio.wait([work])
            except asyncio.CancelledError as error:
                self._hurry = cancelled is not None
                cancelled = error
                work.cancel()
        failure = None if work.cancelled() else work.exception()
        if cancelled:
            raise cancelled from failure
        if self._closed:
            raise SessionClosedError("The session was closed during the reload.")
        if failure:
            raise failure

    async def _reload(self) -> None:
        self._start_over.clear()
        earlier = [*self._steering, *self._follow_up]
        try:
            # Whoever decides about the project may ask the user.
            async with self._dialog:
                models, found = await self._resources.find()
            self._is_broken = True
            try:
                await self._replace_extensions(models, found)
                await self._start("reload")
            except Exception as error:
                text = str(error) if isinstance(error, PpiError) else describe(error)
                raise PpiError(f"{text}\n{_BROKEN}") from error
            self._is_broken = False
        except BaseException as error:
            failed = self._extensions
            if self._is_broken:
                # No dialog of theirs stays open.
                self._first_signal._end()
                self._extensions = self._no_extensions()
                self._clear_statuses()
            # Nobody goes on with what the extensions have asked for.
            self._is_active = self._is_starting = False
            self._start_over.set()
            if self._is_broken:
                try:
                    self._record_no_extensions(error)
                finally:
                    # The last step, because another cancel can end it.
                    await failed.close(HURRY_SECONDS)
            raise
        await self._go_on(earlier)

    async def _replace_extensions(
        self, models: Models, found: Sequence[Source]
    ) -> None:
        self._first_signal._end()
        self._hurry = False
        supervisor = await self._end_extensions("reload")
        self._models = models
        # A changed `httpIdleTimeoutMs` applies from the next request on.
        self._client.timeout = http_timeout(models.idle_seconds)
        new = self._no_extensions()
        # No command or tool of the old ones is there from now on.
        self._extensions = self._no_extensions()
        supervisor.check()
        if self._signal.cancelled:
            raise asyncio.CancelledError
        self._signal = self._first_signal = CancelSignal()
        self._supervisor = _Supervisor(self._signal, lambda: self._hurry)
        try:
            await self._supervisor.finish(new.load_all(found))
            self._supervisor.check()
            if self._signal.cancelled:
                raise asyncio.CancelledError
        except BaseException:
            await new.close(HURRY_SECONDS)
            raise
        new.keep_flags(self._flag_values)
        new.session = self
        self._extensions = new
        # Without its provider, the next prompt says so.
        with suppress(ModelNotFoundError):
            self._renew_model()

    def _no_extensions(self) -> ExtensionHost:
        old = self._extensions
        return ExtensionHost(
            old._report, self._cwd, self._models, old.handed, old.child_options
        )

    async def _end_extensions(
        self, reason: Literal["quit", "reload", "new", "resume"]
    ) -> "_Supervisor":
        """Let them clean up, for a limited time, and take away what they leave."""
        self._signal = CancelSignal()
        # Nobody may be there any more to answer.
        self._signal._end()
        supervisor = self._supervisor = _Supervisor(
            self._signal, lambda: self._hurry, GRACE_SECONDS
        )
        if self._compactions:
            # They tell the extensions that asked for them that it is over.
            await _Supervisor(self._signal, lambda: self._hurry, GRACE_SECONDS).finish(
                self._end_compactions()
            )
        await self._notify({"type": "session_shutdown", "reason": reason})
        await self._extensions.close(HURRY_SECONDS)
        if self._children or self._creations:
            # Nobody else would stop their tools, and what their extensions have started.
            closing = _Supervisor(self._signal, lambda: self._hurry)
            for creation in self._creations:
                creation.cancel()
            with _audit.acting(_audit.PARENT):
                await closing.finish(
                    *(child.close() for child in self._children),
                    *map(_ended, self._creations),
                )
            self._children.clear()
            supervisor.failures += closing.failures
        if reason == "reload":
            self._clear_statuses()
        return supervisor

    def _clear_statuses(self) -> None:
        for key in self._statuses:
            if self._ui:
                self._ui.set_status(key, None)
        self._statuses.clear()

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
        """Create a session for a part of the work, with a conversation of its own.

        It gets the directory, the settings, the approval of the project, the values of
        flags, the instructions, skills and prompt templates, and new instances of the extensions, all as this session loaded them last.
        The code of extensions from files is the one that this session runs, whatever is
        on disk by now. Of the built-in extensions it only gets `check`, `loop_guard`,
        `fallback` and `presets`, if they are on here. A child session cannot have children.

        One of the extensions may be a permission gate. So this raises an ExtensionError if
        one does not load or fails in `session_start`, and a PpiError if one did not load
        here, or does less in the child session than here at this moment: if it has fewer
        handlers of an event that can prevent or change something, or if a tool or the
        provider of the model is another one there. What an extension has only remembered,
        such as a mode that a command switched on, is not compared. It is
        passed on only if the extension does so with `ExtensionAPI.hand_on`.

        `session_dir` is the directory to save it in, under a new name. It can begin with
        `~`, and a relative one is in the directory of this session. The header then names
        the file of this session. Without it, the child session is not saved.

        `model` and `thinking_level` are by default those of this session. `tools` can
        only name tools that are active in it, which are also the default. One that was
        registered since the extensions started can be missing in the child session.

        `ui` answers the dialogs. An extension can pass its `ctx.ui`, or an interface that
        calls it, if `ctx.has_ui`. By default nobody answers. A status text is not shown,
        because it would replace the one of this session. `append_system_prompt` of
        this session is not passed on. Later failures of the extensions are reported as
        those of this session.

        `options` is a mapping that fits in JSON, and the only way to tell the extensions
        of the child session something beyond what they are handed on: each reads a copy
        with `ExtensionAPI.child_options`, and an empty mapping elsewhere. An extension
        that does not know a key ignores it, so no gate changes with it. It raises a
        TypeError if it does not fit in JSON, and changes nothing.

        Close it after use, for example with `async with`. This session closes it when it
        closes or reloads, but `abort()` here does not stop it. If that happens while it is
        being created, this raises a SessionClosedError.

        Cancelling this stops the creation, and waits until the extensions have stopped.
        Cancelling it again cuts their time short.
        """
        if self._closed:
            raise SessionClosedError(
                "This session is closed. Open it again to create a child session."
            )
        if self._is_child:
            raise PpiError("A child session cannot have a child session of its own.")
        if self._is_broken:
            if self._is_starting:
                raise SessionBusyError(_RELOADING)
            raise PpiError(f"The last reload failed. {_BROKEN}")
        active = list(self._active_tools())
        if options is None:
            options = {}
        if not isinstance(options, Mapping):
            raise TypeError("options must be a mapping of keys and JSON values")
        try:
            passed = cast(Mapping[str, object], json_copy(dict(options)))
        except (TypeError, ValueError, RecursionError) as error:
            raise TypeError(f"options must fit in JSON: {error}") from None
        given = _Options(
            active if tools is None else tools,
            # What was wanted, because another model may have that level.
            thinking_level
            or (
                self._wanted_level
                if self._is_level_chosen or self._model.is_known
                else None
            ),
            append_system_prompt,
            None,
            ui,
            self._check,
        )
        if failed := self._extensions.failed:
            raise PpiError(
                "A child session needs all extensions of its parent, because each can be "
                f"a permission gate. {failed}\nRepair or remove it, and then /reload."
            ) from failed
        if unknown := sorted(set(tools or ()) - set(active)):
            raise PpiError(
                "A child session can only have tools that are active in its parent, and "
                f"not {', '.join(map(repr, unknown))}. Choose from: "
                f"{', '.join(active) or '(none)'}."
            )
        parent = {"parentSession": str(self._file.path)} if self._file.persist else {}
        file = SessionFile.new(
            self._cwd,
            persist=session_dir is not None,
            folder=None if session_dir is None else Path(session_dir),
            **parent,
        )
        host, values = self._extensions, self._flag_values
        given.handed = host.to_hand_on()
        given.child_options = passed

        def report(error: ExtensionError) -> None:
            # One that did not start may not have registered its permission gate.
            if error.event in (None, "session_start"):
                raise error
            # The parent has the same extensions, and has told of these.
            if error.event in ("register_tool", "extend_tool"):
                return
            host._report(error)

        async def create() -> AgentSession:
            child = self._creations[creation] = await _loaded(
                file,
                self._resources.for_child(host.for_child()),
                report,
                given,
                lambda flags: {
                    flag.name: values[flag.name]
                    for flag in flags
                    if flag.name in values
                },
                model or f"{self._model.provider}/{self._model.id}",
            )
            await _started(child)
            self._children = [item for item in self._children if not item._closed]
            self._children.append(child)
            return child

        # Its own task, so that the end of this session can stop it and wait for it.
        creation = asyncio.create_task(create())
        self._creations[creation] = None
        creation.add_done_callback(self._creations.pop)
        cancelled = None
        while not creation.done():
            try:
                await asyncio.wait([creation])
            except asyncio.CancelledError as error:
                if not cancelled:
                    creation.cancel()
                elif child := self._creations[creation]:
                    child._hurry_up(creation)
                cancelled = error
        if cancelled:
            # It can have been created just now, and nobody has got it.
            if not creation.cancelled() and not creation.exception():
                with suppress(Exception):
                    await creation.result().close()
            raise cancelled
        if creation.cancelled():
            raise SessionClosedError(
                "The parent session was closed or reloaded before its child session was "
                "ready."
            )
        return creation.result()

    def check_child_session(self, child: "AgentSession") -> None:
        """Raise a PpiError if a child session may do what is no longer allowed here.

        Call it right before each further prompt of a child session that you keep. Tools
        can have been turned off here since, and an extension can have switched on a mode,
        such as a permission gate, of which its instance there knows nothing.

        So each tool of the child session must still be active here, each extension must
        hand on the same as when the child session was created, and what is compared then
        must still hold. Built-in extensions may hand on something else: none is a gate.
        """
        if child not in self._children or child._closed or child._is_broken:
            raise PpiError(
                "This is no open child session of this session. Create a new one."
            )
        self._extensions.check_handed_on(
            child._extensions, child._all_tools(), self._active_tools()
        )
        self._check(child)

    def _check(self, child: "AgentSession") -> None:
        """Raise if a permission gate may be missing in the child session."""
        self._extensions.check_child(child._extensions, child._all_tools())
        name = f"{child._model.provider}/{child._model.id}"
        ours, theirs = self._models.find(name), child._models.find(name)
        if _way(ours) != _way(theirs):
            raise PpiError(
                f"The provider {ours.provider!r} is not the same in the child session as "
                "in its parent, so messages and the API key could go to another address. "
                "An extension must register a provider each time its function is called, "
                "and not later. Repair it, and then /reload."
            )

    @property
    def is_closed(self) -> bool:
        """Whether it has ended, also by a session that replaces it."""
        return self._ending is not None and self._ending.done()

    async def close(self) -> None:
        """Stop a running prompt and release all that the session holds. Safe to repeat.

        `session_shutdown` handlers of extensions get two seconds. Cancelling the task
        that awaits this cuts that short.

        Do not await this in a tool or a handler: it would wait for itself.
        """
        await self._close("quit")

    async def _close(self, reason: Literal["quit", "new", "resume"]) -> None:
        self._closed = True
        self._first_signal._end()
        is_first = not self._ending
        # Its own task, so that a cancelled caller leaves nothing open.
        ending = self._ending = self._ending or asyncio.create_task(
            self._shut_down(reason)
        )
        cancelled = None
        while not ending.done():
            try:
                await asyncio.wait([ending])
            except asyncio.CancelledError as error:
                cancelled = error
                self._hurry = True
                (self._run if self._run and self._is_running else ending).cancel()
        failure = None if ending.cancelled() else ending.exception()
        if cancelled:
            raise cancelled from failure
        if failure and is_first:
            raise failure

    async def _shut_down(self, reason: Literal["quit", "new", "resume"]) -> None:
        self._start_over.set()
        self._stop_from_outside()
        while self._run and not self._run.done():
            # The end of the event loop cancels this as well. The time of the run is
            # limited, and extensions must not hear of the end before it is over.
            with suppress(asyncio.CancelledError):
                await asyncio.wait([self._run])
        while self._commands:
            for command in self._commands:
                command.cancel()
            with suppress(asyncio.CancelledError):
                await asyncio.wait(self._commands)
        while self._reloading and not self._reloading.done():
            self._reloading.cancel()
            with suppress(asyncio.CancelledError):
                await asyncio.wait([self._reloading])
        try:
            supervisor = await self._end_extensions(reason)
        finally:
            if reason != "quit":
                # What one leaves behind must not show anything in the next session.
                self._extensions = self._no_extensions()
                self._clear_statuses()
            self._file.close()
            await self._client.aclose()
        supervisor.check()

    async def _end_compactions(self) -> None:
        try:
            await asyncio.wait(self._compactions)
        finally:
            for task in self._compactions:
                task.cancel()

    async def _start(self, reason: "_Reason | Literal['reload']") -> None:
        """Let the extensions begin."""
        self._record_extensions(reason)
        await self._notify({"type": "session_start", "reason": reason})
        self._supervisor.check()
        if self._signal.cancelled:
            # The supervisor took note of it and went on.
            raise asyncio.CancelledError
        if self._check_child:
            self._check_child(self)
        # Only now, because extensions may register tools when they start.
        available = {**_tools.TOOLS, **self._extensions.tools()}
        unknown = sorted((self._allowed or set()) - available.keys())
        # A child session may lack one that its parent got only since it started.
        if unknown and not self._is_child:
            raise PpiError(
                f"There is no tool named {', '.join(map(repr, unknown))}. Choose from: "
                f"{', '.join(available)}."
            )

    async def _go_on(self, earlier: list[_Queued]) -> None:
        """Begin the runs that the extensions asked for while they started.

        What was queued `earlier` still waits for the next prompt.
        """
        self._is_starting = False
        self._start_over.set()
        if self._compactions:
            # Otherwise they would stop the first prompt.
            await asyncio.wait(self._compactions)
        queued = [*self._steering, *self._follow_up]
        new = [item for item in queued if all(item is not one for one in earlier)]
        if new and not self._is_running:
            queue = self._steering if new[0] in self._steering else self._follow_up
            self._is_active = True
            self._begin_alone(new[0])
            if self._is_running or new[0].extension:
                queue.remove(new[0])
            # Otherwise the user gets back what could not be sent.

    @property
    def _is_running(self) -> bool:
        return bool(self._run and not self._run.done())

    def _begin(
        self, work: Callable[[], Coroutine[Any, Any, None]]
    ) -> asyncio.Task[None]:
        if self._is_broken:
            raise PpiError(f"The last reload failed. {_BROKEN}")
        # A provider can have been registered again since the last run.
        model = self._models.renewed(self._model)
        self._use(model, request_key(model))
        self._signal = CancelSignal(self._record_abort)
        self._hurry = False
        self._supervisor = _Supervisor(
            self._signal, lambda: self._hurry, stopping=self._stopping
        )
        # Its own task, so that the run can record how it ended before the caller goes on.
        # An extension may have started it, but what happens in it is not its doing.
        with _audit.acting({}):
            run = self._run = asyncio.create_task(work())
        run.add_done_callback(lambda _, signal=self._signal: signal._end())
        return run

    def _begin_alone(self, first: _Queued) -> None:
        """Start a run that nobody waits for, so the extension answers for its errors."""

        is_custom = first.message["role"] == "custom"
        action = "send_message" if is_custom else "send_user_message"

        def report(error: BaseException | None) -> None:
            if isinstance(error, Exception):
                self._extensions.report(first.extension or "", action, error)

        try:
            run = self._begin(lambda: self._work(first))
        except PpiError as error:
            self._is_active = False
            report(error)
        else:
            run.add_done_callback(
                lambda run: None if run.cancelled() else report(run.exception())
            )

    def _hurry_up(self, work: asyncio.Task[Any]) -> None:
        """Do what a second Ctrl-C does, for one in the parent."""
        if not self._hurry:
            self._hurry = True
            work.cancel()

    def _stopping(self, is_hurried: bool) -> list[asyncio.Task[Any]]:  # noqa: FBT001
        """What is about to end the child sessions that are being stopped.

        They limit their time themselves. If we must hurry, so must they, and then we only
        wait for their runs and creations, where a change to a file can have begun.
        """
        found: list[asyncio.Task[Any]] = []
        for child in self._children:
            if child._run and child._is_running and child._signal.cancelled:
                found.append(child._run)
                if is_hurried:
                    child._hurry_up(child._run)
            elif child._ending and not child._ending.done() and not is_hurried:
                found.append(child._ending)
        for creation, child in self._creations.items():
            if creation.cancelling() and not creation.done():
                found.append(creation)
                if is_hurried and child:
                    child._hurry_up(creation)
        return found

    def _stop_from_outside(self) -> None:
        """For callers that have the session, which an extension gets only of a child."""
        with _audit.acting(self._outsider()):
            self._stop()

    def _outsider(self) -> _audit.Actor:
        """Who calls a method of the session. Empty for an application."""
        who = _audit.actor()
        return _audit.PARENT if self._is_child and who else who

    def _stop(self) -> None:
        if self._run and not self._run.done() and not self._signal.cancelled:
            self._signal._set()
            # Not at once, because a run that has not started yet would never record
            # the user's message.
            asyncio.get_running_loop().call_soon(self._run.cancel)

    def _fail(self, error: Exception) -> None:
        """End the run with an error that something else than the run came upon."""
        if self._is_starting:
            # Raised here, it would look like a failure of the extension.
            self._supervisor.failures.append(error)
            self._signal._set()
            return
        if not self._is_running or asyncio.current_task() is self._run:
            raise error
        self._supervisor.failures.append(error)
        self._stop()

    def _emit(self, event: AgentEvent) -> None:
        for listener in list(self._listeners):
            try:
                # An extension may have caused the event, but the listener acts itself.
                with _audit.acting({}):
                    listener(event)
            except Exception as error:  # noqa: BLE001
                self._fail(error)

    def _emit_queue(self) -> None:
        self._emit(
            {
                "type": "queue_update",
                "steering": self.get_steering_messages(),
                "followUp": self.get_follow_up_messages(),
            }
        )

    def _context(self, command: CancelSignal | None = None) -> ExtensionContext:
        """`command` is the signal of a command, which belongs to no run."""
        host = self._extensions
        signal, thread = command or self._signal, threading.get_ident()
        loop = asyncio.get_running_loop()

        def stop() -> None:
            # An extension may have kept the context of an earlier run.
            if command or signal is self._signal:
                self._stop()

        def check() -> None:
            if host is not self._extensions:
                raise SessionClosedError(
                    "This instance of the extension was replaced by a reload or by "
                    "another session, so it cannot do anything any more."
                )

        def abort() -> None:
            check()
            # Tools that are not async call this from their own thread.
            if threading.get_ident() == thread:
                stop()
            else:
                loop.call_soon_threadsafe(stop)

        def compact(
            custom_instructions: str | None = None,
            *,
            on_complete: Callable[[CompactionResult], object] | None = None,
            on_error: Callable[[PpiError], object] | None = None,
        ) -> None:
            check()
            who = _audit.actor()
            requested = self._requested(who, custom_instructions)

            def start() -> None:
                work = self._compact_later(
                    who, custom_instructions, requested, on_complete, on_error
                )
                task = loop.create_task(work)
                self._compactions.add(task)
                task.add_done_callback(self._compactions.discard)

            if threading.get_ident() == thread:
                start()
            else:
                loop.call_soon_threadsafe(start)

        session = ReadonlySession(self._file)
        models = ModelRegistry(self._models, self._extensions, self._client, signal)
        ui = ExtensionUI(
            self._ui,
            signal,
            self._dialog,
            None if self._is_child else self._statuses,
            # The command that asked for the reload still tells how it went.
            lambda: (
                host is not self._extensions
                and (command is None or command._ended.is_set())
            ),
            self._note,
            self._can_redact_results,
        )
        has_ui = self._ui is not None and self._ui.has_user
        return ExtensionContext(
            self._cwd,
            self._model,
            models,
            session,
            signal,
            abort,
            compact,
            ui,
            has_ui,
            self._resources.is_trusted,
            lambda: self.context_usage,
        )

    def _can_redact_results(self) -> bool:
        return any(map(self._extensions.handles, ("tool_result", "message_end")))

    async def _notify(self, event: Notice) -> None:
        if self._extensions.handles(event["type"]):
            await self._supervisor.finish(
                self._extensions.notify(event, self._context())
            )

    async def _tell(self, event: AgentEvent, notice: Notice | None = None) -> None:
        """Tell the extensions and then, as in pi, the subscribers.

        `notice` is what the extensions get if they are told more.
        """
        await self._notify(notice or cast(Notice, event))
        self._emit(event)
        self._supervisor.check()

    def _enqueue(self, queued: _Queued) -> None:
        if self._closed:
            raise SessionClosedError(
                "This session is closed. Create a new one to send a message."
            )
        if queued.behavior not in (None, "steer", "followUp"):
            raise ValueError(
                f'A message is sent as "steer" or "followUp", not {queued.behavior!r}'
            )
        is_last = queued.behavior == "followUp"
        (self._follow_up if is_last else self._steering).append(queued)
        self._emit_queue()

    async def _next_queued(
        self, *queues: list[_Queued]
    ) -> list[UserMessage | CustomMessage]:
        """Take one message out, because as in pi each one gets its own turn.

        It is the first one of the first queue that has any. After an abort all stay.
        """
        # `input` handlers can send more, so all queues are looked at again after each.
        while not self._signal.cancelled and (
            queue := next(filter(None, queues), None)
        ):
            queued = queue.pop(0)
            self._taken.append(queued)
            self._emit_queue()
            # shortcut: unlike in pi, `input` handlers see a message only when it is its
            # turn. Ask them at once when a user interface has commands that must work
            # while the agent does.
            content = queued.message["content"]
            if message := await self._input(queued):
                if not self._signal.cancelled:
                    if self._expand(queued):
                        return [message]
                    self._taken.remove(queued)
                    continue
                if not queued.is_seen:
                    # The handlers will be asked again, so they get the same text.
                    message["content"] = content
                break
            self._taken.remove(queued)
        return []

    def _put_back(self) -> None:
        """Queue what was taken and not saved, because the run ended before that."""
        if taken := self._taken:
            self._taken = []
            for queued in reversed(taken):
                if queued.typed:
                    queued.message["content"] = queued.typed
                    queued.typed = None
                is_last = queued.behavior == "followUp"
                (self._follow_up if is_last else self._steering).insert(0, queued)
            self._emit_queue()

    async def _input(self, queued: _Queued) -> UserMessage | CustomMessage | None:
        """What extensions make of a message, or None if one took care of it."""
        message = queued.message
        if (
            message["role"] == "custom"
            or queued.is_seen
            or not self._extensions.handles("input")
        ):
            return message
        event: InputEvent = {
            "type": "input",
            "text": _text(message),
            "source": "extension" if queued.extension else "interactive",
        }
        if images := _images(message):
            # As in pi, only if there are any.
            event["images"] = images
        if queued.behavior:
            event["streamingBehavior"] = queued.behavior
        is_handled = False

        async def ask() -> None:
            nonlocal is_handled
            is_handled = await self._extensions.input(event, self._context())
            queued.is_seen = True

        await self._supervisor.finish(ask())
        self._supervisor.check()
        # A handler changes the text, never the images: `message_end` can.
        message["content"] = _content(event["text"], images)
        return None if is_handled else message

    def _expand(self, queued: _Queued) -> bool:
        """Put in the skill or prompt template that the user calls.

        Returns False if that fails. As with other commands, nothing is sent then.
        """
        message = queued.message
        # As in pi, not what an extension sends.
        if message["role"] == "custom" or queued.extension:
            return True
        text = _text(message)
        try:
            expanded = self._resources.guidance.expand(text)
        except ExtensionError as error:
            assert error.event and isinstance(error.__cause__, Exception)
            self._extensions.report(error.extension, error.event, error.__cause__)
            return False
        if expanded != text:
            queued.typed = message["content"]
            message["content"] = _content(expanded, _images(message))
        return True

    # The next methods are for ExtensionAPI, which describes them.

    def _send_message(
        self,
        extension: str,
        message: CustomMessage,
        trigger_turn: bool | None,
        deliver_as: Literal["steer", "followUp", "nextTurn"],
    ) -> None:
        if deliver_as not in ("steer", "followUp", "nextTurn"):
            raise ValueError(
                'A message is delivered as "steer", "followUp" or "nextTurn", not '
                f"{deliver_as!r}"
            )
        if deliver_as == "nextTurn":
            self._next_prompt.append(message)
        elif self._is_active and trigger_turn is not False:
            self._enqueue(_Queued(message, deliver_as, extension))
        elif trigger_turn:
            self._start_with(_Queued(message, extension=extension))
        elif self._is_active:
            # Now it could come between a tool call and its result.
            self._after_turn.append(message)
        else:
            self._add(message)

    def _send_user_message(
        self, extension: str, text: str, deliver_as: _Delivery | None
    ) -> None:
        if not isinstance(text, str):
            raise TypeError(f"The message must be a string, not {text!r}")
        who = _audit.acting_for(extension)
        queued = _Queued(_user_message(text), deliver_as, extension, sent_by=who)
        if not self._is_active:
            self._start_with(queued)
        elif deliver_as:
            self._enqueue(queued)
        else:
            raise SessionBusyError(
                'The agent is working. Pass deliver_as="steer" to send the message '
                'before its next answer, or "followUp" to send it after the last one.'
            )

    def _start_with(self, queued: _Queued) -> None:
        if self._closed or self._is_running:
            # The run that ends goes on with it. As in pi, each gets its own answer.
            queued.behavior = "followUp"
            self._enqueue(queued)
            return
        queued.behavior = None
        # As in pi, what is sent from now on is steering or a follow-up.
        self._is_active = True
        if self._is_starting:
            self._enqueue(queued)
        else:
            self._begin_alone(queued)

    def _append_entry(self, custom_type: str, data: object) -> None:
        fields = {} if data is None else {"data": data}
        self._file.append(
            "custom", save=self._file.exists, customType=custom_type, **fields
        )

    def _note(
        self, kind: str, actor: _audit.Actor | None = None, **more: object
    ) -> bool:
        """Record what happened. By default, the extension that acts now did it.

        If that cannot be saved the run ends, as with a message, so no tool starts. This
        then returns False, or raises if nothing runs.
        """
        who = _audit.actor() if actor is None else actor
        # What extensions do on their own must not change a session that nobody uses.
        # Something of the opening still waits then.
        is_unused = (
            self._file.has_unsaved
            and not self._is_running
            and "extension" in who
            and "command" not in who
        )
        try:
            self._save_note(kind, {**who, **more}, save=not is_unused)
        except SessionFileError as error:
            if self._ending and not (self._is_running or self._commands):
                self._supervisor.failures.append(error)
            else:
                self._fail(error)
            return False
        return True

    def _change(
        self, kind: str, extension: str, before: object, after: object
    ) -> dict[str, object]:
        """What the entry about a change holds of it: nothing, unless that is wanted."""
        if not self._models.audits_changes:
            return {}
        try:
            parts = difference(before, after)
        except RecursionError:
            # It is nested too deeply. The change counts all the same.
            return {}
        branch = self._file.branch
        return {"change": self._known_changes.refer(branch, kind, extension, parts)}

    def _save_note(
        self, kind: str, fields: Mapping[str, object], *, save: bool = True
    ) -> None:
        self._file.append(
            "custom",
            save=save and self._file.exists,
            customType=_audit.TYPE,
            data={"kind": kind, **fields},
        )

    def _record_extensions(self, reason: "_Reason | Literal['reload']") -> None:
        """Record the code that acts in the session from now on.

        It waits for the next entry until the session is used, so that one that is only
        looked at stays as it is.
        """
        self._save_note(
            "extensions_loaded",
            {
                "reason": reason,
                "ppi": version("ppi-agent"),
                "extensions": self._extensions.descriptions(),
            },
            save=reason == "reload" and not self._file.has_unsaved,
        )

    def _record_no_extensions(self, failure: BaseException) -> None:
        """Record that a reload has failed, so no permission gate is there any more."""
        error, who = failure.__cause__ or failure, {}
        if isinstance(error, ExtensionError):
            error, who = error.__cause__ or error, {"extension": error.extension}
        try:
            self._save_note(
                "extensions_removed",
                {**who, "error": type(error).__name__},
                save=not self._file.has_unsaved,
            )
        except SessionFileError as unsaved:
            raise PpiError(f"{failure}\n{unsaved}") from failure

    def _record_given_up(self, handler: _audit.Actor | None) -> None:
        """Record that something is saved without what the handler wanted to change."""
        if handler:
            self._note("handler_failed", handler, error="CancelledError")

    def _record_abort(self) -> None:
        """Record who aborted the run: an extension, or else the user or a failure."""
        supervisor, fields = self._supervisor, _audit.actor()
        if supervisor.failures:
            fields = {"error": type(supervisor.failures[0]).__name__}
        try:
            self._save_note("run_aborted", fields)
        except SessionFileError as error:
            supervisor.failures.append(error)

    def _append_usage(self, record: UsageRecord) -> None:
        self._file.append("usage", save=self._file.exists, **record)
        self._usage = total_usage([self._usage, record["usage"]])

    def _all_tools(self) -> dict[str, RegisteredTool]:
        return {
            name: tool
            for name, tool in self._extensions.extended(
                {**_tools.TOOLS, **self._extensions.tools()}
            ).items()
            if self._allowed is None or name in self._allowed
        }

    def _active_tools(self) -> dict[str, RegisteredTool]:
        return {
            name: tool
            for name, tool in self._all_tools().items()
            if name not in self._inactive
        }

    def _set_active_tools(self, extension: str, names: Sequence[str]) -> None:
        tools = [name for name in self._all_tools() if name in names]
        if tools != list(self._active_tools()):
            who = _audit.acting_for(extension)
            if not self._note("active_tools_changed", who, tools=tools):
                # The run ends with the error.
                return
        self._inactive = self._all_tools().keys() - set(names)

    def _add(self, message: CustomMessage) -> None:
        """Add a message to the conversation that is not part of a turn."""
        self._emit({"type": "message_start", "message": message})
        self._save(message)
        self._emit({"type": "message_end", "message": message})

    def _save(self, message: AgentMessage, sent_by: _audit.Actor | None = None) -> str:
        """Returns the ID of the entry.

        `sent_by` is recorded: the extension that sent a message of the user.
        """
        # The file starts with the first message of the user or the model, as in pi.
        save = self._file.exists or message["role"] in ("user", "assistant")
        if message["role"] == "custom":
            fields = {
                name: value
                for name, value in message.items()
                if name not in ("role", "timestamp")
            }
            entry_id = self._file.append("custom_message", save=save, **fields)
        else:
            with self._file.together():
                entry_id = self._file.append(
                    "message", save=save and not sent_by, message=message
                )
                if sent_by:
                    # After it and with its ID, so that a fork gets both or none.
                    note = {"kind": "user_message_sent", **sent_by, "entryId": entry_id}
                    self._file.append(
                        "custom", save=save, customType=_audit.TYPE, data=note
                    )
        self._messages.append(message)
        self._run_messages.append(message)
        if message["role"] == "assistant" or message["role"] == "toolResult":
            # As in pi, what a tool spent on model calls counts too.
            if usage := message.get("usage"):
                self._usage = total_usage([self._usage, usage])
        return entry_id

    async def _record[M: AgentMessage](self, message: M) -> tuple[M, str]:
        """Let the extensions replace a message, and add what they made of it.

        Returns that, and the ID of its entry.
        """
        given = message
        if self._extensions.handles("message_end"):
            event: MessageEnd = {"type": "message_end", "message": message}
            asked: dict[str, _audit.Actor | None] = {}
            await self._supervisor.finish(
                self._extensions.message_end(
                    event, self._context(), lambda who: asked.update(now=who)
                )
            )
            self._record_given_up(asked.get("now"))
            if event["message"] is not message:
                replaced = with_unique_ids(event["message"], self._messages)
                message = cast(M, replaced)
        waiting = [*([self._first] if self._first else []), *self._taken]
        sent_by = next((one.sent_by for one in waiting if one.message is given), None)
        entry_id = self._save(message, sent_by)
        # Only now, because a message that cannot be saved must not be lost.
        self._taken = [queued for queued in self._taken if queued.message is not given]
        self._next_prompt = [item for item in self._next_prompt if item is not given]
        # Subscribers come last, because they may fail.
        self._emit({"type": "message_end", "message": message})
        self._supervisor.check()
        return message, entry_id

    async def _work(self, first: _Queued) -> None:
        """All that a prompt leads to, until nothing is left to do."""
        self._first = first
        try:
            try:
                message = await self._input(first)
                if message and not self._expand(first):
                    message = None
            finally:
                self._is_active = False
            while True:
                aborted = message is not None and await self._answer(message)
                if aborted or self._signal.cancelled:
                    break
                # What extensions sent after the agent was done, or while the first
                # message was looked at.
                queued = await self._next_queued(self._steering, self._follow_up)
                if not queued:
                    break
                message = queued[0]
        finally:
            self._put_back()
        self._supervisor.check()

    async def _compact_later(
        self,
        who: _audit.Actor,
        custom_instructions: str | None,
        requested: dict[str, object],
        on_complete: Callable[[CompactionResult], object] | None,
        on_error: Callable[[PpiError], object] | None,
    ) -> None:
        """For an extension, which does not wait for it."""
        await self._start_over.wait()
        try:
            try:
                result = await self._compact_for(who, custom_instructions, requested)
            except PpiError as error:
                if on_error:
                    await call_extension(on_error, error)
            else:
                if on_complete:
                    await call_extension(on_complete, result)
        except Exception as error:  # noqa: BLE001
            # For a file, that is the name of the extension.
            code = getattr(on_complete or on_error, "__code__", None)
            name = code.co_filename if code else "unknown"
            self._extensions.report(name, "compact", error)

    async def _compact_alone(
        self,
        instructions: str | None,
        requested: dict[str, object] | None,
        done: list[CompactionResult],
    ) -> None:
        """The run of `compact()`, with what was sent while it lasted."""
        earlier = [*self._steering, *self._follow_up]
        failure = None
        try:
            result = await _compaction.compact(
                *(self, self._request(), "manual"),
                instructions=instructions,
                requested=requested,
            )
            assert result
            done.append(result)
        except CompactionError as error:
            failure = error
        while not self._signal.cancelled and (
            new := [
                queued
                for queued in (*self._steering, *self._follow_up)
                if all(queued is not one for one in earlier)
            ]
        ):
            queue = self._steering if new[0] in self._steering else self._follow_up
            queue.remove(new[0])
            self._taken.append(new[0])
            self._emit_queue()
            await self._work(new[0])
        if failure:
            raise failure

    async def _compact(
        self, reason: CompactionReason, failed: str | None = None
    ) -> bool:
        """Returns whether the conversation is shorter now. If not, the run goes on."""
        if self._signal.cancelled:
            return False
        try:
            is_shorter = bool(
                await _compaction.compact(self, self._request(), reason, failed=failed)
            )
            if is_shorter:
                # What `session_compact` handlers add belongs into the next request.
                self._add_waiting()
            return is_shorter
        except CompactionError as error:
            # Subscribers have heard of it.
            self._has_failed_to_compact |= not isinstance(error, _compaction.Cancelled)
            if reason == "overflow":
                # Another model could have summarized it, so the run ends for that.
                self._is_outage = isinstance(error, _compaction.Outage)
            return False

    async def _compact_if_full(self) -> None:
        # Each try costs as much as a request, so the next prompt is soon enough.
        if self._has_failed_to_compact:
            return
        settings = self._models.compaction(self._model)
        if not _compaction.is_full(self._messages, self._model, settings):
            return
        if self._extensions.handles("context"):
            # Past the point, but `context` handlers may make the request shorter than
            # that. Ask them what they would send; nothing is recorded, as nothing changed.
            sent, removed = await self._sent_messages(asking=True)
            size = self._request_size(sent, removed)
            if self._signal.cancelled or (
                size is not None
                and not _compaction.is_past(size, self._model, settings)
            ):
                return
        await self._compact("threshold")

    def _request(self) -> Request:
        """For the present model, also if it is changed before the request is sent."""
        client, model, key = self._client, self._model, self._key
        level = self._level
        return lambda system, messages: stream(
            client, key, model, level, system, messages, unchanged
        )

    def _omit(self, entry_id: str) -> None:
        """Take a failed answer out of the conversation. It stays in the file."""
        self._file.append("context_edit", targetId=entry_id, replacement=None)
        self._messages = conversation(self._file.branch)

    def _max_retries(self) -> int:
        given = self._models.retry
        return given.get("maxRetries", MAX_RETRIES) if given.get("enabled", True) else 0

    def _retry_seconds(self, attempt: int) -> float:
        """The wait before this retry: as in pi, doubled for each earlier one."""
        given = self._models.retry
        base = given.get("baseDelayMs", RETRY_SECONDS * 1000)
        limit = given.get("maxAgentDelayMs", MAX_AGENT_DELAY_MS)
        # Far beyond any limit, and a larger power would not fit into a float.
        return min(base * 2 ** min(attempt - 1, 64), limit) / 1000

    async def _answer(self, first: UserMessage | CustomMessage) -> bool:
        """Work until the agent settles. Returns whether it was aborted."""
        self._is_active = True
        self._retries = 0
        self._repeats = None
        self._is_outage = False
        self._has_failed_to_compact = False
        outcome = "done"
        try:
            await self._compact_if_full()
            waiting = list(self._next_prompt)
            added = await self._before_start(first)
            self._add_waiting()
            queued = [first, *waiting, *added, *await self._next_queued(self._steering)]
            # As in pi, what is queued goes on after an error, but not after an abort.
            while queued or outcome == "retry":
                outcome = await self._run_agent(queued)
                if outcome == "aborted":
                    break
                later = [self._follow_up] if outcome == "done" else []
                queued = await self._next_queued(self._steering, *later)
        finally:
            self._is_active = False
            self._forced_prompt = None
            self._add_waiting()
        aborted = outcome == "aborted" or self._signal.cancelled
        if aborted and not self._signal.cancelled:
            # The end of the event loop reached the provider first.
            self._record_abort()
        settled: AgentSettled = {"type": "agent_settled", "aborted": aborted}
        if self._is_outage and not aborted:
            settled["isOutage"] = True
        await self._tell(settled)
        return aborted

    def _add_waiting(self, count: int | None = None) -> None:
        for message in self._after_turn[:count]:
            self._after_turn.remove(message)
            self._add(message)

    async def _before_start(
        self, first: UserMessage | CustomMessage
    ) -> list[CustomMessage]:
        if not self._extensions.handles("before_agent_start"):
            return []
        event: BeforeAgentStartEvent = {
            "type": "before_agent_start",
            "messageType": first["role"],
            "systemPrompt": "",
        }
        if first["role"] == "user":
            event["prompt"] = _text(first)
            if images := _images(first):
                # As in pi, only if there are any.
                event["images"] = images
        else:
            event["message"] = first
        changes = AgentStartChanges()

        def current_prompt() -> str:
            change = self._system_change(self._active_tools())
            changed = [*self._messages, *([change] if change else [])]
            sections = request_system_message(changed)["sections"]
            return "\n\n".join(filter(None, sections.values()))

        await self._supervisor.finish(
            self._extensions.before_agent_start(
                event, self._context(), current_prompt, changes
            )
        )
        self._supervisor.check()
        self._forced_prompt = changes.system_prompt
        return changes.messages

    async def _run_agent(
        self, messages: list[UserMessage | CustomMessage]
    ) -> Literal["done", "aborted", "retry"]:
        """Work until there is nothing left to do, or the provider fails."""
        signal = self._signal
        self._run_messages = []
        run = asyncio.current_task()
        assert run
        await self._tell({"type": "agent_start"})
        for index in itertools.count():
            await self._tell(
                {"type": "turn_start"},
                {"type": "turn_start", "turnIndex": index, "timestamp": _now()},
            )
            if messages or not signal.cancelled:
                await self._declare_tools()
            if messages:
                self._has_recovered = False
            for message in messages:
                await self._tell({"type": "message_start", "message": message})
                await self._record(message)
            others, removed = await self._sent_messages()
            if signal.cancelled:
                # As in pi, a run that ends during its tools ends with an empty answer.
                # The provider gives up at its first wait, before it sends anything.
                run.cancel()
            # Read together, so that no other provider gets the key after a switch.
            model, key, level = self._model, self._key, self._level
            system = request_system_message(self._messages)
            if self._forced_prompt is not None:
                system["sections"] = {"": self._forced_prompt}
            if self._repeats and not signal.cancelled:
                self._note("request_retried", None, **self._repeats)
            self._repeats = None
            size = self._request_size(others, removed)
            reply = stream(
                self._client, key, model, level, system, others, self._prepare, size
            )
            entry_id, transient, overflow, is_empty = "", False, False, False
            async with _closing(reply):
                async for event in reply:
                    if event["type"] == "message_end":
                        # From the provider, whatever extensions make of the message.
                        ended = event["message"]
                        # The function of an extension says itself that it is done.
                        if model._stream_simple is None and _is_empty(ended):
                            is_empty = True
                            ended = self._as_failed(ended)
                        transient = event["transient"] or is_empty
                        overflow = event["overflow"] or _is_cut_off(ended, model)
                        _, entry_id = await self._record(
                            with_unique_ids(ended, self._messages)
                        )
                        # The provider's count of this answer is of the request without it.
                        self._removed[entry_id] = removed
                    else:
                        await self._tell(event)
                        if signal.cancelled:
                            # The provider missed it if handlers were running.
                            run.cancel()
            answer = self._messages[-1]
            results: list[ToolResultMessage] = []
            assert answer["role"] == "assistant"
            can_retry = transient and self._retries < self._max_retries()
            self._is_outage = transient and not can_retry
            failed = can_retry or answer["stopReason"] in ("error", "aborted")
            if self._retries and not can_retry and answer["stopReason"] != "error":
                self._end_retries(answer)
            if not failed:
                results = await self._run_tools(answer, signal)
            await self._tell(
                {"type": "turn_end", "message": answer, "toolResults": results},
                {
                    "type": "turn_end",
                    "turnIndex": index,
                    "message": answer,
                    "toolResults": results,
                },
            )
            if can_retry and not signal.cancelled:
                return await self._retry(answer, entry_id, is_empty=is_empty)
            self._add_waiting()
            if failed:
                break
            if answer["stopReason"] != "length":
                self._has_recovered = False
            if results or self._steering or self._follow_up:
                await self._compact_if_full()
            later = [] if results else [self._follow_up]
            messages = await self._next_queued(self._steering, *later)
            if not messages and not results:
                break
        await self._end_agent()
        if self._retries:
            self._end_retries(answer)
        compacts = self._models.compaction(self._model)["enabled"]
        if overflow and compacts and not (signal.cancelled or self._has_recovered):
            # Once for each request, because a second time would not help either.
            self._has_recovered = True
            if await self._compact("overflow", entry_id):
                self._repeats = {"request": "answer", "cause": "overflow"}
                return "retry"
            if signal.cancelled and failed:
                # As when the wait for a retry is interrupted, an aborted answer follows.
                self._omit(entry_id)
                return "retry"
        elif not failed:
            await self._compact_if_full()
        aborted = signal.cancelled or answer["stopReason"] == "aborted"
        return "aborted" if aborted else "done"

    async def _end_agent(self, *, can_retry: bool = False) -> bool:
        """Returns whether another run follows. As in pi, extensions are not told."""
        messages = list(self._run_messages)
        await self._notify({"type": "agent_end", "messages": messages})
        # A handler may have ended it all.
        will_retry = can_retry and not self._signal.cancelled
        self._emit({"type": "agent_end", "messages": messages, "willRetry": will_retry})
        self._supervisor.check()
        return will_retry

    def _as_failed(self, answer: AssistantMessage) -> AssistantMessage:
        """An empty answer, with what the user needs to know about it."""
        reason = f"{answer['provider']} ended the answer without text or a tool call."
        if self._retries >= self._max_retries():
            reason += " Continue the session with another prompt."
        return {**answer, "stopReason": "error", "errorMessage": reason}

    async def _retry(
        self, failed: AssistantMessage, entry_id: str, *, is_empty: bool
    ) -> Literal["aborted", "retry"]:
        """Take the failed answer out of the conversation, and wait.

        If the wait is cancelled, the next attempt ends as aborted before it sends
        anything.
        """
        # As in pi, what comes later waits for the end of the next turn.
        waiting = len(self._after_turn)
        # As in pi, each attempt is a run of its own.
        if not await self._end_agent(can_retry=True):
            if self._retries:
                self._end_retries(failed)
            return "aborted"
        self._omit(entry_id)
        # Not before, because it would come between the answer and its edit.
        self._add_waiting(waiting)
        last = self._messages[-1]
        # Once is enough for several such answers in a row.
        if is_empty and not (
            last["role"] == "custom" and last["customType"] == _EMPTY_ANSWER
        ):
            self._add(
                {
                    "role": "custom",
                    "customType": _EMPTY_ANSWER,
                    "content": [{"type": "text", "text": _EMPTY_ANSWER_TEXT}],
                    "display": False,
                    "timestamp": _now(),
                }
            )
        self._retries += 1
        seconds = self._retry_seconds(self._retries)
        self._emit(
            {
                "type": "auto_retry_start",
                "attempt": self._retries,
                "maxAttempts": self._max_retries(),
                "delayMs": round(seconds * 1000),
                "errorMessage": failed.get("errorMessage", ""),
            }
        )
        try:
            await asyncio.sleep(seconds)
        except asyncio.CancelledError:
            # The end of the event loop cancels us too.
            self._signal._set()
        self._repeats = {
            "request": "answer",
            "cause": "failed",
            "attempt": self._retries,
        }
        self._supervisor.check()
        return "retry"

    def _end_retries(self, answer: AssistantMessage) -> None:
        failed = answer["stopReason"] == "error"
        is_aborted = answer["stopReason"] == "aborted" or (
            failed and self._signal.cancelled
        )
        end: AutoRetryEnd = {
            "type": "auto_retry_end",
            "success": not failed and not is_aborted,
            "attempt": self._retries,
        }
        if is_aborted:
            end["finalError"] = "Retry cancelled"
        elif failed:
            end["finalError"] = answer.get("errorMessage", "")
        self._retries = 0
        self._emit(end)

    async def _sent_messages(
        self, *, asking: bool = False
    ) -> tuple[list[AgentMessage], Removed]:
        """The conversation as extensions want it in the next request, and how many tokens
        their handlers took out of it, by the estimate: the text and the images apart,
        either negative if they added something.

        With `asking`, nothing is recorded of what they would change, because nothing is
        sent: ppi only wants to know how large the request would be.
        """
        event: ContextEvent = {
            "type": "context",
            "messages": [
                message for message in self._messages if message["role"] != "system"
            ],
        }
        before = _text_and_images(event["messages"])
        if self._extensions.handles("context") and not self._signal.cancelled:
            await self._supervisor.finish(
                self._extensions.context(event, self._context(), asking=asking)
            )
            self._supervisor.check()
        after = _text_and_images(event["messages"])
        return event["messages"], (before[0] - after[0], before[1] - after[1])

    def _removed_rate(self) -> Mapping[str, Removed | None] | None:
        """What the handlers took out of the request of each answer, for the rate of a
        compaction. None without handlers: then nothing was taken out, and a session that
        was continued keeps its rate."""
        return self._removed if self._extensions.handles("context") else None

    def _removed_then(self) -> Removed | None:
        """What the handlers took out of the request whose answer `input_tokens` starts
        from, which is the last answer that the provider counted. Nothing if there is
        none, as after a compaction, and None if this process does not know, as after the
        session was continued.
        """
        for entry, messages in reversed(projected(self._file.branch)):
            for message in messages:
                if message["role"] == "assistant" and message["usage"]["totalTokens"]:
                    return self._removed.get(entry["id"])
        return (0, 0)

    def _request_size(self, sent: list[AgentMessage], removed: Removed) -> int | None:
        """About how many tokens the next request has, with what the handlers make of it.

        None without handlers, or if nobody knows what they removed before: the messages
        that are sent then say it best.
        """
        if not self._extensions.handles("context"):
            return None
        if (removed_then := self._removed_then()) is None:
            return None
        system = request_system_message(self._messages)
        if self._forced_prompt is not None:
            system["sections"] = {"": self._forced_prompt}
        # Not from what the handlers return: they may have lowered the usage themselves,
        # and what they add after the last answer would count twice.
        own = [message for message in self._messages if message["role"] != "system"]
        taken = sum(removed) - sum(removed_then)
        return request_size([system, *own], [system, *sent], taken)

    async def _prepare(self, payload: dict[str, Any]) -> dict[str, Any]:
        """The body of a request as extensions want it."""
        if self._extensions.handles("before_provider_request"):
            event: BeforeProviderRequestEvent = {
                "type": "before_provider_request",
                "payload": payload,
            }
            await self._supervisor.finish(
                self._extensions.before_provider_request(event, self._context())
            )
            payload = event["payload"]
            if self._signal.cancelled:
                # The supervisor took note of it and went on.
                raise asyncio.CancelledError
        return payload

    async def _declare_tools(self) -> None:
        """Tell the model what became of the tools and the prompt since the last request."""
        # Before the first request, so that an extension that extends a tool nobody has
        # is told of once. A tool that `--tools` leaves out is still registered.
        self._extensions.unknown_extensions(
            self._extensions.tools() | _tools.TOOLS.keys()
        )
        self._tools = self._active_tools()
        if change := self._system_change(self._tools):
            await self._tell({"type": "message_start", "message": change})
            await self._record(change)

    def _system_change(self, tools: dict[str, RegisteredTool]) -> SystemMessage | None:
        wanted: SystemMessage = {
            "role": "system",
            "content": "",
            "sections": _prompt_sections(
                self._cwd, tools, self._append_system_prompt, self._resources.guidance
            ),
            "toolsAdded": [tool.declaration for tool in tools.values()],
            "timestamp": _now(),
        }
        return system_change(self._messages, wanted)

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
        supervisor = self._supervisor
        for batch in [[call] for call in calls] if in_order else [calls]:
            truncated = answer["stopReason"] == "length"
            for result in await self._run_batch(batch, truncated, supervisor):
                with supervisor.keep_going():
                    await self._tell({"type": "message_start", "message": result})
                with supervisor.keep_going():
                    result, _ = await self._record(result)
                results.append(result)
        supervisor.check()
        return results

    async def _run_batch(
        self, calls: list[ToolCall], truncated: bool, supervisor: "_Supervisor"
    ) -> list[ToolResultMessage]:
        """Check the calls in order, run them together, return results in that order."""
        signal = supervisor.signal
        ctx = self._context()
        results: dict[int, ToolResultMessage] = {}
        announced: set[int] = set()
        started: dict[int, float] = {}
        # What tools returned, in case the extensions do not finish with it.
        returned: dict[int, tuple[ToolResult, bool]] = {}
        asked: dict[int, _audit.Actor | None] = {}
        """The handler that has the result now."""
        changing = asyncio.Lock()
        """Held by one change of a file, until the handlers of its result are done."""
        ready: list[tuple[int, RegisteredTool, dict[str, object], list[str]]] = []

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
                "timestamp": _now(),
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
                    arguments, changed_by = await self._extensions.before_call(
                        tool, call["id"], tool.check(call["arguments"]), ctx
                    )
                except ToolError as error:
                    # It may have been given up, and only now returned.
                    if index not in results:
                        await tell(conclude(index, to_result(str(error)), True))
                else:
                    ready.append((index, tool, arguments, changed_by))

        async def run(
            index: int,
            tool: RegisteredTool,
            arguments: dict[str, object],
            changed_by: list[str],
            updates: asyncio.Queue[ToolExecutionUpdate | None],
            published: asyncio.Event,
        ) -> None:
            call = calls[index]
            about = {"toolCallId": call["id"], "toolName": call["name"]}
            if changed_by and not signal.cancelled:
                self._note(
                    "changed_input_ran",
                    about,
                    changedBy=changed_by,
                    input=tool.own(arguments),
                )
            args = arguments if changed_by else call["arguments"]
            # Whatever an extension made of its own cancellation, nothing starts now. The
            # same is true if the changed input could not be saved.
            if signal.cancelled:
                updates.put_nowait(None)
                return
            loop = asyncio.get_running_loop()

            def update(partial: str | ToolResult) -> ToolExecutionUpdate:
                return {
                    "type": "tool_execution_update",
                    "toolCallId": call["id"],
                    "toolName": call["name"],
                    "args": args,
                    "partialResult": to_result(partial),
                }

            def progress(partial: str | ToolResult) -> None:
                # Tools that are not async call this from their own thread.
                loop.call_soon_threadsafe(updates.put_nowait, update(partial))

            if changed_by:
                # Before it starts, so that nobody is shown what does not run.
                self._emit(update({"content": []}))

            returning = asyncio.Event()
            if tool.changes_files:
                supervisor.changes[asyncio.current_task()] = returning
                # Counts if the change is given up before it returns.
                returned[index] = to_result(_tools.HUNG_CHANGE), True
            started[index] = time.perf_counter()
            result: ToolResult
            is_error = False
            tool_ctx = ToolContext(**vars(ctx), call_id=call["id"], progress=progress)
            try:
                who = {"extension": tool.extension, **about} if tool.extension else {}
                with _audit.acting(who):
                    result = await tool.run(
                        arguments,
                        owned(tool_ctx, tool.extension) if tool.extension else tool_ctx,
                    )
                    is_error = result.pop("isError", False)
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

            def take(event: ToolResultEvent) -> None:
                result: ToolResult = {"content": event["content"]}
                if "details" in event:
                    result["details"] = event["details"]
                if "usage" in event:
                    result["usage"] = event["usage"]
                # At once, so that it counts although a later handler is given up. The
                # audit says so, and it may have taken out a secret.
                returned[index] = result, event["isError"]

            await self._extensions.after_call(
                event,
                ctx,
                lambda: index not in results,
                lambda who: asked.update({index: who}),
                take,
            )
            if index not in results:
                await tell(conclude(index, *returned[index]))

        async def change(
            index: int,
            tool: RegisteredTool,
            arguments: dict[str, object],
            changed_by: list[str],
            updates: asyncio.Queue[ToolExecutionUpdate | None],
            published: asyncio.Event,
        ) -> None:
            # The lock serves them in their order. The next change would otherwise be
            # made while the handlers of `tool_result` look at what this one left.
            try:
                async with changing:
                    await run(index, tool, arguments, changed_by, updates, published)
            finally:
                # Also if it was cancelled while it waited.
                updates.put_nowait(None)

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
            start = change if item[1].changes_files else run
            work += [
                start(*item, updates, published),
                publish(item[0], updates, published),
            ]
        await finish(*work)
        for who in asked.values():
            self._record_given_up(who)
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
            available = ", ".join(self._tools) or "(none)"
            raise ToolError(f"Tool {name} not found. Available tools: {available}")
        if "argumentsError" in call:
            error = call["argumentsError"]
            # A cut-off call says so itself; the heading below would blame the quotes.
            if is_cut_off(call):
                raise ToolError(f'Tool call "{name}" was not executed. {error}')
            raise ToolError(f'Invalid arguments for tool "{name}": {error}')
        return tool


@asynccontextmanager
async def _closing(reply: AsyncGenerator[object]) -> AsyncGenerator[None]:
    """Like `aclosing`, but a cancellation meanwhile does not hide why it is closed."""
    try:
        yield
    finally:
        # The provider answers a cancellation with one more event, which is an error here.
        with suppress(RuntimeError):
            await reply.aclose()


def _is_empty(answer: AgentMessage) -> TypeGuard[AssistantMessage]:
    """Whether it ended normally, but has neither text nor a tool call."""
    return (
        answer["role"] == "assistant"
        and answer["stopReason"] in ("stop", "toolUse")
        and not any(
            block["type"] == "toolCall"
            or (block["type"] == "text" and block["text"].strip())
            for block in answer["content"]
        )
    )


def _is_cut_off(answer: AgentMessage, model: Model) -> bool:
    """Whether the model stopped before its own output limit, for lack of context."""
    return (
        answer["role"] == "assistant"
        and answer["stopReason"] == "length"
        and answer["usage"]["output"] < (model.max_tokens or 0)
    )


async def _ended(task: asyncio.Task[AgentSession]) -> None:
    await asyncio.wait([task])


def _way(model: Model) -> tuple[object, ...]:
    """How requests get to the model."""
    # Each instance of an extension has its own function.
    is_streamed = model._stream_simple is not None
    return model.base_url, model.key_variable, model.api, is_streamed


class _Supervisor:
    """Runs tools and handlers in tasks that the run can give up.

    In the task of the run itself, an extension could swallow its cancellation.
    """

    def __init__(
        self,
        signal: CancelSignal,
        is_hurried: Callable[[], bool],
        seconds: float = math.inf,
        stopping: Callable[[bool], list[asyncio.Task[Any]]] = lambda _: [],
    ) -> None:
        """`seconds` is the time for all work, also if nothing is cancelled.

        `stopping` gets whether they must hurry, and returns what ends the child sessions
        that are being stopped. The work may wait for them, or have changed files there.
        """
        self._stopping = stopping
        self._stopping_limit = math.inf
        self.signal = signal
        self.changes: dict[asyncio.Task[Any] | None, asyncio.Event] = {}
        """Set once the tool of the task, which changes a file, has returned."""
        self._is_hurried = is_hurried
        self.failures: list[BaseException] = []
        """What subscribers and saving raised. For the caller to raise in the end."""
        self._deadline = asyncio.get_running_loop().time() + seconds
        self._overtime = False

    @contextmanager
    def keep_going(self) -> Generator[None]:
        try:
            yield
        except Exception as error:  # noqa: BLE001
            self.failures.append(error)
            self.signal._set()

    def check(self) -> None:
        """Raise the first failure."""
        if self.failures:
            raise self.failures[0]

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
        if running:
            # Once, so that the limits of several calls do not add up.
            limit = now() + CHANGE_SECONDS + CLOSE_SECONDS
            self._stopping_limit = min(self._stopping_limit, limit)
        # A child session began to stop at the same time as we, or later. Nobody knows which
        # work waits for it.
        spared = running and self._stop_children()
        if not spared:
            # In the order of the calls, so that events of those given up come in that order.
            for task in tasks:
                task.cancel()
        # A change to a file that has begun goes on after that, and its result counts.
        changing = running & self.changes.keys()
        await self._wait_for_changes(changing)
        # What cleans up when it is cancelled gets a moment for that, and so do the
        # handlers of a change that ended only now.
        running = await self._wait_a_moment(running)
        while running:
            if ends := self._stop_children():
                with suppress(asyncio.CancelledError):
                    await asyncio.wait(
                        ends,
                        timeout=self._stopping_limit - now(),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
            elif spared:
                spared = False
                for task in tasks:
                    task.cancel()
            else:
                break
            # For the work to return what became of it, or to stop its own child sessions.
            running = await self._wait_a_moment(running)
        for task in running & changing:
            # Again, because a cancel by the end of the event loop can hide the first one.
            task.cancel(_changes.GIVE_UP)

    async def _wait_a_moment(
        self, running: set[asyncio.Task[None]]
    ) -> set[asyncio.Task[None]]:
        """Returns those that still run."""
        now = asyncio.get_running_loop().time
        end = now() + HURRY_SECONDS
        while running and now() < end:
            with suppress(asyncio.CancelledError):
                done, running = await asyncio.wait(running, timeout=end - now())
                self._failed(done)
        return running

    def _stop_children(self) -> list[asyncio.Task[Any]]:
        if asyncio.get_running_loop().time() >= self._stopping_limit:
            return []
        return self._stopping(self._is_hurried())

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


def _user_message(text: str, images: Sequence[ImageContent] = ()) -> UserMessage:
    return {"role": "user", "content": _content(text, images), "timestamp": _now()}


def _content(text: str, images: Sequence[ImageContent] = ()) -> list[Content]:
    """The text and then the images, as the content of a message of the user.

    With an empty text the text block is left out only if there are images: a prompt
    without either is what it always was.
    """
    block: TextContent = {"type": "text", "text": text}
    return [*([block] if text or not images else []), *images]


def _checked_images(images: Sequence[ImageContent]) -> list[ImageContent]:
    """The images as new blocks, after looking at each one.

    A wrong one is a TypeError if it is no image at all, and a ValueError if its
    `data` or `mimeType` is wrong. Its data is never in the message.
    """
    if isinstance(images, (str, bytes, dict)) or not isinstance(images, Sequence):
        raise TypeError(
            f"images must be a list of ImageContent blocks, not {type(images).__name__}"
        )
    checked: list[ImageContent] = []
    for number, given in enumerate(images, 1):
        where = f"image {number} of {len(images)}"
        if not isinstance(given, Mapping):
            raise TypeError(
                f"{where} is no ImageContent block, but {type(given).__name__}"
            )
        if given.get("type") != "image":
            raise TypeError(
                f'{where} is no image: its type is {str(given.get("type"))[:40]!r}, not "image"'
            )
        kind, data = given.get("mimeType"), given.get("data")
        if not isinstance(kind, str) or not MIME.fullmatch(kind):
            raise ValueError(
                f"{where} has no mimeType of an image: {str(kind)[:40]!r}. "
                "Use image/png, image/jpeg, image/gif or image/webp."
            )
        if not isinstance(data, str):
            raise TypeError(
                f"{where} has data that is no string, but {type(data).__name__}"
            )
        if not data:
            raise ValueError(f"{where} has no data: the image is empty")
        try:
            is_decoded = bool(base64.b64decode(data, validate=True))
        except ValueError:
            is_decoded = False
        if not is_decoded:
            raise ValueError(f"{where} has data that is not base64, or is empty")
        checked.append({"type": "image", "data": data, "mimeType": kind})
    return checked


def _text(message: UserMessage) -> str:
    return "".join(b["text"] for b in message["content"] if b["type"] == "text")


def _images(message: UserMessage) -> list[ImageContent]:
    return [b for b in message["content"] if b["type"] == "image"]


def _texts(queue: list[_Queued]) -> list[str]:
    return [
        _text(queued.message) for queued in queue if queued.message["role"] == "user"
    ]


def _now() -> int:
    return time.time_ns() // 1_000_000


def _prompt_sections(
    cwd: str, tools: dict[str, RegisteredTool], addendum: str, guidance: Guidance
) -> dict[str, str | None]:
    snippets = [
        f"- {name}: {tool.snippet}" for name, tool in tools.items() if tool.snippet
    ]
    rules = [
        *(
            ["Use bash for file operations like ls, rg, find"]
            if "bash" in tools
            else []
        ),
        *(rule for tool in tools.values() for rule in tool.guidelines),
        "Be concise in your responses",
        "Show file paths clearly when working with files",
    ]
    # In order, and each one once.
    listed = "\n".join(f"- {rule}" for rule in dict.fromkeys(rules) if rule)
    return {
        "preamble": "You are a coding assistant running inside ppi, a coding agent "
        "harness. Help users inspect files, run commands, and modify code.",
        "tools": "<tools>\n"
        + ("\n".join(snippets) or "(none)")
        + "\n\nAdditional tools may be "
        "available.\n</tools>",
        "rules": f"<rules>\n{listed}\n</rules>",
        **({"addendum": f"<addendum>\n{addendum}\n</addendum>"} if addendum else {}),
        **guidance.sections(tools),
        "cwd": f"<cwd>\n{cwd}\n</cwd>",
    }


def _text_and_images(messages: list[AgentMessage]) -> Removed:
    """The estimate of the text of the messages and of their images, apart."""
    images = sum(
        image_tokens(block)
        for message in messages
        if message["role"] in ("user", "toolResult", "custom")
        for block in images_in(cast(list[Content], message["content"]))
    )
    return sum(map(estimated_tokens, messages)) - images, images
