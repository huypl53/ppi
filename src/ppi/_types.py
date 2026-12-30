"""Messages and events in pi's own shape, which is also what a session file stores."""

import traceback
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from pydantic import ConfigDict, Field, with_config

ThinkingLevel = Literal["off", "minimal", "low", "medium", "high", "xhigh", "max"]
"""How much a model is asked to think before it answers, from little to much."""

# A session of pi, or of a later version, has fields that we do not know. Without this,
# messages would be as strict as what an extension returns them in, and be refused there.
_open = with_config(ConfigDict(extra="allow"))


@_open
class TextContent(TypedDict):
    type: Literal["text"]
    text: str
    textSignature: NotRequired[str]
    """What OpenAI's Responses API needs back with the text, as JSON."""


@_open
class ImageContent(TypedDict):
    # A provider refuses every later request of a conversation that holds a broken image.
    type: Literal["image"]
    data: Annotated[str, Field(pattern="^[A-Za-z0-9+/]+={0,2}$")]
    """The file as base64, without the start of a data URL."""
    mimeType: Annotated[str, Field(pattern="^image/(png|jpeg|gif|webp)$")]


Content = Annotated[TextContent | ImageContent, Field(discriminator="type")]


@_open
class ThinkingContent(TypedDict):
    type: Literal["thinking"]
    thinking: str
    thinkingSignature: NotRequired[str]
    """What the provider needs back with it, in a form of its own."""
    redacted: NotRequired[bool]


@_open
class ToolCall(TypedDict):
    type: Literal["toolCall"]
    id: str
    name: str
    arguments: dict[str, object]
    argumentsError: NotRequired[str]
    """Why the model's arguments could not be read, with the text it sent."""


@_open
class Tool(TypedDict):
    """What the model is told about a tool. The parameters are a JSON Schema."""

    name: str
    description: str
    parameters: dict[str, Any]


@_open
class Cost(TypedDict):
    input: float
    output: float
    cacheRead: float
    cacheWrite: float
    total: float


@_open
class Usage(TypedDict):
    input: int
    output: int
    cacheRead: int
    cacheWrite: int
    reasoning: NotRequired[int]
    """The part of the output that was reasoning, if the API is OpenAI's Responses."""
    totalTokens: int
    cost: Cost


class ContextUsage(TypedDict):
    """How full the context is, in pi's shape. What is not known is None."""

    tokens: int | None
    """What the next request would have: the last count of the provider, and an estimate
    of what came later. ppi compacts by this number. None before the first request."""
    contextWindow: int | None
    """How many tokens the model can have."""
    percent: float | None
    """The share of the window that is used. It can be more than 100."""


@_open
class ToolReference(TypedDict):
    name: str


@_open
class SystemMessage(TypedDict):
    """The system prompt, in named sections that together are what the model gets.

    A later one holds only the sections and tools that changed. None removes a section.
    """

    role: Literal["system"]
    content: str
    sections: dict[str, str | None]
    toolsAdded: NotRequired[list[Tool]]
    toolsRemoved: NotRequired[list[ToolReference]]
    timestamp: int


@_open
class UserMessage(TypedDict):
    role: Literal["user"]
    content: list[Content]
    timestamp: int


@_open
class AssistantMessage(TypedDict):
    role: Literal["assistant"]
    content: list[TextContent | ThinkingContent | ToolCall]
    api: str
    provider: str
    model: str
    responseModel: NotRequired[str]
    """The model that answered, if the provider names another one than was asked for."""
    responseId: NotRequired[str]
    usage: Usage
    stopReason: Literal["pending", "stop", "length", "toolUse", "error", "aborted"]
    errorMessage: NotRequired[str]
    timestamp: int


@_open
class ToolResultMessage(TypedDict):
    role: Literal["toolResult"]
    toolCallId: str
    toolName: str
    content: list[Content]
    details: NotRequired[object]
    usage: NotRequired[Usage]
    isError: bool
    durationMs: NotRequired[int]
    """How long the tool ran. Missing if it did not run."""
    timestamp: int


type Message = SystemMessage | UserMessage | AssistantMessage | ToolResultMessage


@_open
class CustomMessage(TypedDict):
    """A message from an extension. The model reads it as if the user had sent it."""

    role: Literal["custom"]
    customType: str
    content: list[Content]
    display: bool
    """Whether a user interface should show it."""
    details: NotRequired[object]
    """Data for extensions and applications, which the model does not see."""
    timestamp: int


type AgentMessage = Annotated[
    SystemMessage | UserMessage | AssistantMessage | ToolResultMessage | CustomMessage,
    Field(discriminator="role"),
]


# A misspelt field must be an error: ignoring it could let through what it should stop.
@with_config(ConfigDict(extra="forbid"))
class NewCustomMessage(TypedDict):
    """What an extension passes to add a `CustomMessage`."""

    customType: str
    """Names the kind of message, so that the extension finds its own again."""
    content: str | list[Content]
    display: bool
    details: NotRequired[object]
    """Must fit in JSON."""


class TextDelta(TypedDict):
    type: Literal["text_delta"]
    contentIndex: int
    delta: str


@with_config(ConfigDict(extra="forbid"))
class TokenCounts(TypedDict, total=False):
    """What a request used. ppi works out the cost from the prices of the model."""

    input: Annotated[int, Field(ge=0)]
    """Without what was read from or written to a cache."""
    output: Annotated[int, Field(ge=0)]
    cacheRead: Annotated[int, Field(ge=0)]
    cacheWrite: Annotated[int, Field(ge=0)]


@with_config(ConfigDict(extra="forbid"))
class StreamTextDelta(TypedDict):
    type: Literal["text_delta"]
    delta: str
    signature: NotRequired[str]
    """What the provider needs back with the text, as its `textSignature`. The text is
    then complete, and more of it starts a new block."""


@with_config(ConfigDict(extra="forbid"))
class StreamThinkingDelta(TypedDict):
    type: Literal["thinking_delta"]
    delta: str
    signature: NotRequired[str]
    """The same for thinking, as its `thinkingSignature`."""


@with_config(ConfigDict(extra="forbid"))
class StreamToolCall(TypedDict):
    type: Literal["toolcall_end"]
    toolCall: ToolCall


@with_config(ConfigDict(extra="forbid"))
class StreamUsage(TypedDict):
    """All that the request has used so far. The last one counts."""

    type: Literal["usage"]
    usage: TokenCounts


@with_config(ConfigDict(extra="forbid"))
class StreamDone(TypedDict):
    type: Literal["done"]
    reason: Literal["stop", "length", "toolUse"]


type StreamEvent = (
    StreamTextDelta | StreamThinkingDelta | StreamToolCall | StreamUsage | StreamDone
)
"""What the `stream_simple` function of a provider yields."""


@with_config(ConfigDict(extra="forbid"))
class UsageRecord(TypedDict):
    """What an extension passes to `append_usage`."""

    kind: str
    """Names what the model was used for."""
    provider: str
    model: str
    usage: Usage
    note: NotRequired[str]


class AgentStart(TypedDict):
    type: Literal["agent_start"]


class SubscriberTurnStart(TypedDict):
    type: Literal["turn_start"]


class MessageStart(TypedDict):
    type: Literal["message_start"]
    message: AgentMessage


class MessageUpdate(TypedDict):
    type: Literal["message_update"]
    message: AssistantMessage
    assistantMessageEvent: TextDelta


class MessageEnd(TypedDict):
    type: Literal["message_end"]
    message: AgentMessage


class ToolExecutionStart(TypedDict):
    type: Literal["tool_execution_start"]
    toolCallId: str
    toolName: str
    args: dict[str, object]


@with_config(ConfigDict(extra="forbid"))
class ToolResult(TypedDict):
    """What a tool returns if it has more to say than plain text."""

    content: list[Content]
    """What the model sees."""
    details: NotRequired[object]
    """Data for extensions and applications, stored in the session. Must fit in JSON."""
    usage: NotRequired[Usage]
    """What the tool itself spent on model calls."""
    isError: NotRequired[bool]
    """True reports a failure, as an exception does, but keeps the details and the usage."""


class ToolExecutionUpdate(TypedDict):
    """What a tool tells while it runs.

    The first one, without any text, comes before the tool starts if an extension has
    changed the input. The `args` are then those that really run.
    """

    type: Literal["tool_execution_update"]
    toolCallId: str
    toolName: str
    args: dict[str, object]
    partialResult: ToolResult


class ToolExecutionEnd(TypedDict):
    type: Literal["tool_execution_end"]
    toolCallId: str
    toolName: str
    result: ToolResult
    isError: bool
    durationMs: NotRequired[int]


class SubscriberTurnEnd(TypedDict):
    type: Literal["turn_end"]
    message: Message
    toolResults: list[ToolResultMessage]


class AgentEndEvent(TypedDict):
    """`agent_end` as extensions get it."""

    type: Literal["agent_end"]
    messages: list[AgentMessage]


class SubscriberAgentEnd(AgentEndEvent):
    """`agent_end` as subscribers get it."""

    willRetry: bool
    """Whether another run follows, because the provider failed only for now."""


class AutoRetryStart(TypedDict):
    """The provider failed, and the request is sent again after a wait."""

    type: Literal["auto_retry_start"]
    attempt: int
    maxAttempts: int
    delayMs: int
    errorMessage: str


class AutoRetryEnd(TypedDict):
    type: Literal["auto_retry_end"]
    success: bool
    attempt: int
    finalError: NotRequired[str]


type CompactionReason = Literal["manual", "threshold", "overflow"]
"""Asked for, or the context is almost full, or the provider said that it is."""


@with_config(ConfigDict(extra="forbid"))
class CompactionResult(TypedDict):
    """A summary, and where the part begins that the model still gets word for word."""

    summary: str
    firstKeptEntryId: str
    requestEntryId: NotRequired[str]
    """Not in pi: the message of the user that a compaction keeps word for word, right
    after the summary, because it cut its turn in two."""
    tokensBefore: int
    estimatedTokensAfter: NotRequired[int]
    usage: NotRequired[Usage]
    """What it cost to write the summary."""
    details: NotRequired[object]
    """Those of ppi are the `readFiles` and `modifiedFiles` that were summarized."""


class CompactionStart(TypedDict):
    type: Literal["compaction_start"]
    reason: CompactionReason


class CompactionEnd(TypedDict):
    type: Literal["compaction_end"]
    reason: CompactionReason
    result: NotRequired[CompactionResult]
    """Missing if the conversation stays as it was."""
    aborted: bool
    """Whether the user or an extension cancelled it."""
    willRetry: bool
    """Whether the request that did not fit is sent again."""
    errorMessage: NotRequired[str]


class AgentSettled(TypedDict):
    type: Literal["agent_settled"]
    aborted: bool
    isOutage: NotRequired[Literal[True]]
    """Only there if the last request, or the summary that it needed to fit, failed for
    now, and no retry is left. Pi has none."""


class QueuedMessages(TypedDict):
    """The texts that wait to be sent as messages of the user, in order."""

    steering: list[str]
    followUp: list[str]


class QueueUpdate(QueuedMessages):
    """Only for subscribers: a message was queued, sent or cleared."""

    type: Literal["queue_update"]


type AgentEvent = (
    AgentStart
    | SubscriberTurnStart
    | MessageStart
    | MessageUpdate
    | MessageEnd
    | ToolExecutionStart
    | ToolExecutionUpdate
    | ToolExecutionEnd
    | SubscriberTurnEnd
    | SubscriberAgentEnd
    | AutoRetryStart
    | AutoRetryEnd
    | CompactionStart
    | CompactionEnd
    | AgentSettled
    | QueueUpdate
)


class SessionStartEvent(TypedDict):
    type: Literal["session_start"]
    reason: Literal["startup", "reload", "new", "resume"]


class InterruptEvent(TypedDict):
    type: Literal["interrupt"]


class SessionShutdownEvent(TypedDict):
    type: Literal["session_shutdown"]
    reason: Literal["quit", "reload", "new", "resume"]


class FileOperations(TypedDict):
    """The paths that the built-in tools got in the messages to summarize."""

    read: list[str]
    written: list[str]
    edited: list[str]


class CompactionSettings(TypedDict):
    enabled: bool
    reserveTokens: int
    """The conversation is compacted when less than this is left of the context."""
    keepRecentTokens: int
    """About how much of the end of the conversation is kept."""
    thresholdPercent: NotRequired[float]
    """Not in pi: compact once the context is fuller than this part of it.

    Above 0 and below 100. It takes the place of `reserveTokens` in the decision.
    """


class CompactionPreparation(TypedDict):
    """What a compaction will do."""

    firstKeptEntryId: str
    requestEntryId: NotRequired[str]
    """The message of the user that is kept word for word, right after the summary,
    because the compaction cuts its turn in two. Not in pi."""
    messagesToSummarize: list[AgentMessage]
    turnPrefixMessages: list[AgentMessage]
    """The beginning of a long turn whose end is kept. It is summarized on its own."""
    isSplitTurn: bool
    tokensBefore: int
    previousSummary: NotRequired[str]
    """That of the last compaction, which the new one replaces."""
    fileOps: FileOperations
    settings: CompactionSettings


class SessionBeforeCompactEvent(TypedDict):
    """Sent to extensions before the conversation is compacted."""

    type: Literal["session_before_compact"]
    preparation: CompactionPreparation
    branchEntries: list[dict[str, Any]]
    """All entries that lead to the present, as in the session file."""
    customInstructions: NotRequired[str]
    reason: CompactionReason
    willRetry: bool


@with_config(ConfigDict(extra="forbid"))
class SessionBeforeCompactResult(TypedDict, total=False):
    """What a `session_before_compact` handler returns."""

    cancel: bool
    compaction: CompactionResult
    """Saved instead of the summary that ppi would write."""
    customInstructions: str
    """What matters in the summary that ppi asks the model for. It is added to that of the
    user or application and of earlier handlers, which the event has. Not in pi."""


class SessionCompactEvent(TypedDict):
    """Sent to extensions after a compaction was saved."""

    type: Literal["session_compact"]
    compactionEntry: dict[str, Any]
    """As in the session file."""
    fromExtension: bool
    reason: CompactionReason
    willRetry: bool


class InputEvent(TypedDict):
    """Sent to extensions with what the user wrote, before the agent sees it."""

    type: Literal["input"]
    text: str
    images: NotRequired[list[ImageContent]]
    """The images that come with the text, if there are any. Handlers cannot change them."""
    source: Literal["interactive", "extension"]
    """`extension` if it comes from `send_user_message`."""
    streamingBehavior: NotRequired[Literal["steer", "followUp"]]
    """How it will be queued. Missing if the agent is not working."""


@with_config(ConfigDict(extra="forbid"))
class InputDecision(TypedDict):
    """What an `input` handler returns."""

    action: Literal["continue", "transform", "handled"]
    """`transform` replaces the text. After `handled`, nothing is sent."""
    text: NotRequired[str]
    """The new text, for `transform`."""


class BeforeAgentStartEvent(TypedDict):
    """Sent to extensions before the agent starts to work on a message."""

    type: Literal["before_agent_start"]
    messageType: Literal["user", "custom"]
    prompt: NotRequired[str]
    """The text of the user, if the type is `user`."""
    images: NotRequired[list[ImageContent]]
    """The images that come with the prompt, if there are any."""
    message: NotRequired[CustomMessage]
    """The message of an extension that starts the agent, if the type is `custom`."""
    systemPrompt: str
    """With the changes of earlier handlers."""


@with_config(ConfigDict(extra="forbid"))
class BeforeAgentStartResult(TypedDict, total=False):
    """What a `before_agent_start` handler returns."""

    message: NewCustomMessage
    """Added after the message that starts the agent, and saved."""
    systemPrompt: str
    """Sent instead of the whole system prompt until the agent settles. Not saved."""


class TurnStartEvent(TypedDict):
    """`turn_start` as extensions get it."""

    type: Literal["turn_start"]
    turnIndex: int
    timestamp: int


class TurnEndEvent(SubscriberTurnEnd):
    """`turn_end` as extensions get it."""

    turnIndex: int


@with_config(ConfigDict(extra="forbid"))
class MessageReplacement(TypedDict):
    """What a `message_end` handler returns to replace the message."""

    message: AgentMessage


class ContextEvent(TypedDict):
    """Sent to extensions before each request, without the system messages."""

    type: Literal["context"]
    messages: list[AgentMessage]


@with_config(ConfigDict(extra="forbid"))
class ContextReplacement(TypedDict):
    """What a `context` handler returns to send other messages in this request."""

    messages: list[AgentMessage]


class BeforeProviderRequestEvent(TypedDict):
    """Sent to extensions with the body of a request, in the format of its API."""

    type: Literal["before_provider_request"]
    payload: dict[str, Any]


class ToolCallEvent(TypedDict):
    """Sent to extensions before a tool runs. They may change the input in place."""

    type: Literal["tool_call"]
    toolCallId: str
    toolName: str
    input: dict[str, Any]


@with_config(ConfigDict(extra="forbid"))
class ToolCallDecision(TypedDict):
    """What a `tool_call` handler returns to block the call."""

    block: bool
    reason: NotRequired[str]
    """Told to the model."""


class ToolResultEvent(TypedDict):
    """Sent to extensions after a tool has run, before the model sees the result."""

    type: Literal["tool_result"]
    toolCallId: str
    toolName: str
    input: dict[str, Any]
    content: list[Content]
    details: NotRequired[object]
    usage: NotRequired[Usage]
    isError: bool


@with_config(ConfigDict(extra="forbid"))
class ToolResultPatch(TypedDict, total=False):
    """What a `tool_result` handler returns: the fields to replace."""

    content: list[Content]
    details: object
    usage: Usage
    isError: bool


class PpiError(Exception):
    """Base of every error the SDK raises on purpose."""


class APIKeyError(PpiError):
    """The provider's API key is missing from the environment, or unusable."""


class SessionBusyError(PpiError):
    """A prompt was sent while another one was still running."""


class SessionFileError(PpiError):
    """A session file could not be written, or cannot be read or continued."""


class CompactionError(PpiError):
    """The conversation was not compacted, and is as it was before."""


class SessionClosedError(PpiError):
    """The session was used after it was closed, or closed during a prompt."""


def _leaves(error: BaseException) -> list[BaseException]:
    if isinstance(error, BaseExceptionGroup):
        return [leaf for inner in error.exceptions for leaf in _leaves(inner)]
    return [error]


def describe(error: BaseException, *, with_type: bool = False) -> str:
    """What an exception says, with its type if you ask for it or it says little."""
    texts = []
    for leaf in _leaves(error):
        try:
            text = str(leaf).strip()
        except Exception:  # noqa: BLE001, extensions bring their own exceptions
            text = ""
        # A single word is often only the name of what is missing.
        if with_type or isinstance(leaf, KeyError) or " " not in text:
            text = f"{type(leaf).__name__}: {text}".removesuffix(": ")
        texts.append(text)
    return "; ".join(texts)


class ExtensionError(PpiError):
    """An extension failed, or one of its registrations has no effect.

    The exception that explains it is the `__cause__`.
    """

    def __init__(
        self,
        extension: str,
        event: str | None,
        cause: Exception,
        *,
        doing: str | None = None,
    ) -> None:
        self.extension = extension
        """The path of its file, the full name of its function, or, for an entry point,
        `package:name`, or `builtin:name`. Empty for a skill that could not be read, and
        for a message of the user that waited for a reload and could not be sent then."""
        self.event = event
        """The event it was handling, `register_tool` or `extend_tool` for a registration
        that has no effect, or None if it failed to load."""
        told = doing is not None
        doing = doing or (f"failed in {event}" if event else "could not be loaded")
        where = ""
        for error in (*_leaves(cause), cause, *_leaves(cause.__cause__ or cause)):
            frames = traceback.extract_tb(error.__traceback__)
            # In its own file, and not in a library that it called.
            if own := [frame for frame in frames if frame.filename == extension]:
                where = f" ({own[-1].filename}, line {own[-1].lineno})"
                break
        if extension:
            what = f'Extension "{extension}" {doing}'
        elif event and event.startswith("command /"):
            what = f"The {event} failed"
        else:
            what = "The message that waited for the reload could not be sent"
        # Our own errors say enough without their type, as does what ppi itself says
        # of a registration that has no effect.
        with_type = not told and (bool(extension) or not isinstance(cause, PpiError))
        super().__init__(f"{what}: {describe(cause, with_type=with_type)}{where}")
        self.__cause__ = cause


class SettingsError(PpiError):
    """A setting, or ANTHROPIC_BASE_URL, that cannot be read or used."""


class ModelNotFoundError(PpiError):
    """A model name that fits no provider, or more than one."""
