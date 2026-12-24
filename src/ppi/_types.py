"""Messages and events in pi's own shape, which is also what a session file stores."""

from typing import Any, Literal, NotRequired, TypedDict


class TextContent(TypedDict):
    type: Literal["text"]
    text: str
    textSignature: NotRequired[str]
    """What OpenAI's Responses API needs back with the text, as JSON."""


class ThinkingContent(TypedDict):
    type: Literal["thinking"]
    thinking: str
    thinkingSignature: NotRequired[str]
    redacted: NotRequired[bool]


class ToolCall(TypedDict):
    type: Literal["toolCall"]
    id: str
    name: str
    arguments: dict[str, object]
    argumentsError: NotRequired[str]
    """Why the model's arguments could not be read, with the text it sent."""


class Tool(TypedDict):
    """What the model is told about a tool. The parameters are a JSON Schema."""

    name: str
    description: str
    parameters: dict[str, Any]


class Cost(TypedDict):
    input: float
    output: float
    cacheRead: float
    cacheWrite: float
    total: float


class Usage(TypedDict):
    input: int
    output: int
    cacheRead: int
    cacheWrite: int
    reasoning: NotRequired[int]
    """The part of the output that was reasoning, if the API is OpenAI's Responses."""
    totalTokens: int
    cost: Cost


class ToolReference(TypedDict):
    name: str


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


class UserMessage(TypedDict):
    role: Literal["user"]
    content: list[TextContent]
    timestamp: int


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


class ToolResultMessage(TypedDict):
    role: Literal["toolResult"]
    toolCallId: str
    toolName: str
    content: list[TextContent]
    isError: bool
    durationMs: NotRequired[int]
    """How long the tool ran. Missing if it did not run."""
    timestamp: int


type Message = SystemMessage | UserMessage | AssistantMessage | ToolResultMessage


class TextDelta(TypedDict):
    type: Literal["text_delta"]
    contentIndex: int
    delta: str


class AgentStart(TypedDict):
    type: Literal["agent_start"]


class TurnStart(TypedDict):
    type: Literal["turn_start"]


class MessageStart(TypedDict):
    type: Literal["message_start"]
    message: Message


class MessageUpdate(TypedDict):
    type: Literal["message_update"]
    message: AssistantMessage
    assistantMessageEvent: TextDelta


class MessageEnd(TypedDict):
    type: Literal["message_end"]
    message: Message


class ToolExecutionStart(TypedDict):
    type: Literal["tool_execution_start"]
    toolCallId: str
    toolName: str
    args: dict[str, object]


class ToolResult(TypedDict):
    content: list[TextContent]


class ToolExecutionEnd(TypedDict):
    type: Literal["tool_execution_end"]
    toolCallId: str
    toolName: str
    result: ToolResult
    isError: bool
    durationMs: NotRequired[int]


class TurnEnd(TypedDict):
    type: Literal["turn_end"]
    message: Message
    toolResults: list[ToolResultMessage]


class AgentEnd(TypedDict):
    type: Literal["agent_end"]
    messages: list[Message]


class AgentSettled(TypedDict):
    type: Literal["agent_settled"]


type AgentEvent = (
    AgentStart
    | TurnStart
    | MessageStart
    | MessageUpdate
    | MessageEnd
    | ToolExecutionStart
    | ToolExecutionEnd
    | TurnEnd
    | AgentEnd
    | AgentSettled
)


class PpiError(Exception):
    """Base of every error the SDK raises on purpose."""


class APIKeyError(PpiError):
    """The provider's API key is missing from the environment, or unusable."""


class SessionBusyError(PpiError):
    """A prompt was sent while another one was still running."""


class SessionFileError(PpiError):
    """A session file could not be written, or cannot be read or continued."""


class SessionClosedError(PpiError):
    """The session was used after it was closed, or closed during a prompt."""


class SettingsError(PpiError):
    """A setting, or ANTHROPIC_BASE_URL, that cannot be read or used."""


class ModelNotFoundError(PpiError):
    """A model name that fits no provider, or more than one."""
