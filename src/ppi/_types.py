"""Messages and events in pi's own shape, which is also what a session file stores."""

from typing import Literal, NotRequired, TypedDict


class TextContent(TypedDict):
    type: Literal["text"]
    text: str


class ThinkingContent(TypedDict):
    type: Literal["thinking"]
    thinking: str
    thinkingSignature: NotRequired[str]
    redacted: NotRequired[bool]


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
    totalTokens: int
    cost: Cost


class SystemMessage(TypedDict):
    """The system prompt, in named sections that together are what the model gets."""

    role: Literal["system"]
    content: str
    sections: dict[str, str]
    timestamp: int


class UserMessage(TypedDict):
    role: Literal["user"]
    content: list[TextContent]
    timestamp: int


class AssistantMessage(TypedDict):
    role: Literal["assistant"]
    content: list[TextContent | ThinkingContent]
    api: str
    provider: str
    model: str
    responseModel: NotRequired[str]
    """The model that answered, if the provider names another one than was asked for."""
    responseId: NotRequired[str]
    usage: Usage
    stopReason: Literal["pending", "stop", "length", "error"]
    errorMessage: NotRequired[str]
    timestamp: int


type Message = SystemMessage | UserMessage | AssistantMessage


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


class TurnEnd(TypedDict):
    type: Literal["turn_end"]
    message: Message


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
    """An entry could not be written to the session file."""


class SessionClosedError(PpiError):
    """The session was used after it was closed, or closed during a prompt."""


class SettingsError(PpiError):
    """The settings could not be read, or hold something that cannot be used."""


class ModelNotFoundError(PpiError):
    """A model name that fits no provider, or more than one."""
