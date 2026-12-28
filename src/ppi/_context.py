"""The conversation that a session file holds, as the model gets it, by pi's rules.

A file can come from anywhere, so nothing in an entry is taken for granted.
"""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import cast

from pydantic import TypeAdapter, ValidationError

from ppi._audit import is_audit
from ppi._models import total_usage, unique_ids
from ppi._session_file import Entry, content_text, senders
from ppi._types import (
    AgentMessage,
    AssistantMessage,
    Content,
    CustomMessage,
    ImageContent,
    Message,
    SystemMessage,
    TextContent,
    Tool,
    ToolReference,
    ToolResultMessage,
    Usage,
    UserMessage,
)

EDITABLE = ("user", "assistant", "toolResult", "custom")


@dataclass
class Restored:
    """What a session goes on with. A new one starts with the defaults."""

    messages: list[AgentMessage] = field(default_factory=list)
    usage: Usage = field(default_factory=lambda: total_usage([]))
    model: str | None = None
    """As provider/id."""
    thinking_level: str | None = None


def restore(entries: list[Entry], branch: list[Entry]) -> Restored:
    """`branch` is the part of the entries that leads to the last one."""
    model = level = None
    for entry in branch:
        message = _object(entry.get("message"))
        if entry.get("type") == "thinking_level_change":
            level = _text(entry.get("thinkingLevel"))
        elif entry.get("type") == "model_change":
            model = f"{entry.get('provider')}/{entry.get('modelId')}"
        elif entry.get("type") == "message" and message.get("role") == "assistant":
            model = f"{message.get('provider')}/{message.get('model')}"
    # Other branches and what was compacted cost money too.
    spent = [
        _usage(usage)
        for entry in entries
        for usage in (entry.get("usage"), _object(entry.get("message")).get("usage"))
        if usage
    ]
    return Restored(
        messages=conversation(branch),
        usage=total_usage(spent),
        model=model,
        thinking_level=level,
    )


@dataclass(frozen=True)
class HistoryItem:
    """A message of the conversation, with what the audit tells about it."""

    message: AgentMessage
    extension: str | None = None
    """For a message with the role `user`: the extension that sent it, as in
    `ExtensionError`. None if it was the user or an application."""
    changed_inputs: Mapping[str, dict[str, object]] = field(default_factory=dict)
    """For an answer: the inputs that ran instead of those that it asks for, by the ID of
    the call, where an extension has changed them."""


def history(branch: list[Entry], messages: list[AgentMessage]) -> list[HistoryItem]:
    """`messages` is the conversation that the branch holds."""
    sent_by = senders(branch)
    inputs: dict[str, dict[str, dict[str, object]]] = {}
    answer = ""
    for entry in branch:
        data = _object(entry.get("data")) if is_audit(entry) else {}
        if _object(entry.get("message")).get("role") == "assistant":
            answer = str(entry["id"])
        elif data.get("kind") == "changed_input_ran":
            # An ID can come again in a later answer.
            ran = inputs.setdefault(answer, {})
            ran[_text(data.get("toolCallId"))] = _object(data.get("input"))
    # Only results are moved or left out of a conversation, so the others are in order.
    ids = {
        role: iter(
            [
                str(entry["id"])
                for entry, found in projected(branch)
                for message in found
                if message["role"] == role
            ]
        )
        for role in ("user", "assistant")
    }
    items: list[HistoryItem] = []
    for message in messages:
        id_ = next(ids.get(message["role"], iter(())), "")
        extension = sent_by.get(id_) if message["role"] == "user" else None
        items.append(HistoryItem(message, extension, inputs.get(id_, {})))
    return items


def current_system_message(messages: Iterable[AgentMessage]) -> SystemMessage:
    """What all system messages together say."""
    contents: list[str] = []
    sections: dict[str, str | None] = {}
    tools: dict[str, Tool] = {}
    timestamp = 0
    for message in messages:
        if message["role"] == "system":
            timestamp = timestamp or message["timestamp"]
            contents += [message["content"]] if message["content"] else []
            for name, section in message["sections"].items():
                if section is None:
                    sections.pop(name, None)
                else:
                    sections[name] = section
            for removed in message.get("toolsRemoved", []):
                tools.pop(removed["name"], None)
            for tool in message.get("toolsAdded", []):
                tools[tool["name"]] = tool
    return {
        "role": "system",
        "content": "\n\n".join(contents),
        "sections": sections,
        "toolsAdded": list(tools.values()),
        "timestamp": timestamp,
    }


def system_change(
    messages: list[AgentMessage], wanted: SystemMessage
) -> SystemMessage | None:
    """The message that turns the current prompt and tools into the wanted ones."""
    now = current_system_message(messages)
    sections: dict[str, str | None] = {
        name: section
        for name, section in wanted["sections"].items()
        if now["sections"].get(name) != section
    }
    for name in now["sections"]:
        if name not in wanted["sections"]:
            sections[name] = None
    before = {tool["name"]: tool for tool in now.get("toolsAdded", [])}
    tools = {tool["name"]: tool for tool in wanted.get("toolsAdded", [])}
    added = [tool for name, tool in tools.items() if before.get(name) != tool]
    removed: list[ToolReference] = [
        {"name": name} for name, tool in before.items() if tools.get(name) != tool
    ]
    if not (sections or added or removed):
        return None
    change: SystemMessage = {
        "role": "system",
        "content": "",
        "sections": sections,
        "timestamp": wanted["timestamp"],
    }
    if added:
        change["toolsAdded"] = added
    if removed:
        change["toolsRemoved"] = removed
    return change


def request_system_message(messages: Iterable[AgentMessage]) -> SystemMessage:
    """The current prompt and tools, where the providers look for them."""
    system = current_system_message(messages)
    if system["content"]:
        system["sections"] = {"": system["content"], **system["sections"]}
    return system


def for_provider(message: AgentMessage) -> Message:
    """Providers know nothing of custom messages. As in pi, the user speaks."""
    if message["role"] == "custom":
        return _user(message["content"], message["timestamp"])
    return message


def conversation(branch: list[Entry]) -> list[AgentMessage]:
    return _valid([message for _, found in projected(branch) for message in found])


def projected(branch: list[Entry]) -> list[tuple[Entry, list[AgentMessage]]]:
    """The entries that are still part of the context, with the messages of each.

    The latest compaction comes first, then the request of the user that it keeps word
    for word, followed by the entries that it kept.
    """
    selected, kept = branch, list[Entry]()
    # Those from the request on, because a `context_edit` of it still counts.
    earlier: list[Entry] = []
    places = [i for i, e in enumerate(branch) if e.get("type") == "compaction"]
    if places:
        compaction, before = branch[places[-1]], branch[: places[-1]]
        first = compaction.get("firstKeptEntryId")
        start = next((i for i, e in enumerate(before) if e["id"] == first), len(before))
        kept = [
            entry
            for entry in before[start:]
            if entry.get("type") != "compaction"
            and _object(entry.get("message")).get("role") != "system"
        ]
        place = _kept_request(compaction, before, start)
        if place is not None:
            earlier = before[place:]
            kept = [before[place], *kept]
        selected = [compaction, *kept, *branch[places[-1] + 1 :]]
    edits: dict[object, object] = {}
    for entry in [*earlier, *selected]:
        if entry.get("type") == "context_edit" and "replacement" in entry:
            edits[str(entry.get("targetId"))] = entry["replacement"]

    result: list[tuple[Entry, list[AgentMessage]]] = []
    for index, entry in enumerate(selected):
        messages: list[AgentMessage] = []
        result.append((entry, messages))
        edit = edits.get(entry["id"], {})
        if edit is None:
            continue
        for raw in _raw_messages(entry):
            if raw.get("role") in EDITABLE and "content" in _object(edit):
                raw = {**raw, "content": _object(edit)["content"]}
            message = _message({"timestamp": _time(entry.get("timestamp")), **raw})
            if message is None:
                continue
            if message["role"] == "assistant" and 0 < index <= len(kept):
                # It counts what has been summarized since, and would leave the next
                # answer hardly any room.
                message["usage"]["totalTokens"] = 0
                if message["api"] == "anthropic-messages":
                    # It is signed for the messages that came before it, and the summary
                    # is there now, so Anthropic would refuse it. OpenAI needs it back.
                    message["content"] = [
                        block
                        for block in message["content"]
                        if block["type"] != "thinking"
                    ]
            messages.append(message)
    return result


def _kept_request(compaction: Entry, before: list[Entry], start: int) -> int | None:
    """Where in `before` the message of the user is that the compaction keeps word for
    word, or None. It has to come before the first kept entry, and to be a message of
    the user: a file from elsewhere may say anything.
    """
    id_ = compaction.get("requestEntryId")
    if not isinstance(id_, str):
        return None
    place = next((i for i, e in enumerate(before[:start]) if e["id"] == id_), None)
    if place is None or before[place].get("type") != "message":
        return None
    return (
        place if _object(before[place].get("message")).get("role") == "user" else None
    )


def _raw_messages(entry: Entry) -> list[Entry]:
    match entry.get("type"):
        case "message":
            return [_object(entry.get("message"))]
        case "custom_message":
            names = ("customType", "content", "display", "details")
            fields = {name: entry[name] for name in names if name in entry}
            return [{"role": "custom", **fields}]
        case "branch_summary" if entry.get("summary"):
            return [{"role": "branchSummary", "summary": entry["summary"]}]
        case "compaction":
            summary = {"role": "compactionSummary", "summary": entry.get("summary")}
            return [_object(entry.get("systemMessage")), summary]
    return []


def _message(raw: Entry) -> AgentMessage | None:
    """The message with everything that ppi relies on, or None if it is not for models."""
    content = raw.get("content")
    timestamp = _count(raw.get("timestamp"))
    match raw.get("role"):
        case "system":
            sections = _object(raw.get("sections"))
            system: SystemMessage = {
                "role": "system",
                "content": content_text(content, "\n"),
                "sections": {
                    name: text
                    for name, text in sections.items()
                    if text is None or isinstance(text, str)
                },
                "toolsAdded": [
                    cast(Tool, tool)
                    for tool in _objects(raw.get("toolsAdded"))
                    if isinstance(tool.get("name"), str)
                ],
                "toolsRemoved": [
                    {"name": _text(tool.get("name"))}
                    for tool in _objects(raw.get("toolsRemoved"))
                ],
                "timestamp": timestamp,
            }
            return system
        case "user" | "custom" as role:
            blocks = _blocks(content)
            if role == "user":
                return _user(blocks, timestamp)
            custom: CustomMessage = {
                "role": "custom",
                "customType": _text(raw.get("customType")),
                "content": blocks,
                "display": raw.get("display") is True,
                "timestamp": timestamp,
            }
            if "details" in raw:
                custom["details"] = raw["details"]
            return custom
        case "bashExecution" if not raw.get("excludeFromContext"):
            return _imported("bashExecution", _shell_text(raw), timestamp)
        case "branchSummary":
            text = (
                "The following is a summary of a branch that this conversation came back "
                f"from:\n\n<summary>\n{_text(raw.get('summary'))}</summary>"
            )
            return _imported("branchSummary", text, timestamp)
        case "compactionSummary":
            text = (
                "The conversation history before this point was compacted into the "
                f"following summary:\n\n<summary>\n{_text(raw.get('summary'))}\n"
                "</summary>"
            )
            return _imported("compactionSummary", text, timestamp)
        case "toolResult":
            result: ToolResultMessage = {
                "role": "toolResult",
                "toolCallId": _text(raw.get("toolCallId")),
                "toolName": _text(raw.get("toolName")),
                "content": _blocks(content),
                "isError": raw.get("isError") is True,
                "timestamp": timestamp,
            }
            # The other fields are for applications.
            return {**raw, **result}
        case "assistant":
            blocks = [_block(content)] if isinstance(content, str) else content
            answer = {
                **raw,
                "content": [
                    block
                    for value in _objects(blocks)
                    if (block := _answer_block(value))
                ],
                "api": _text(raw.get("api")),
                "provider": _text(raw.get("provider")),
                "model": _text(raw.get("model")),
                "usage": _usage(raw.get("usage")),
                "stopReason": _text(raw.get("stopReason")) or "stop",
                "timestamp": timestamp,
            }
            return cast(AssistantMessage, answer)
    return None


def _valid(messages: list[AgentMessage]) -> list[AgentMessage]:
    """The conversation as every provider accepts it, with the prompt at its start.

    An ID stands for one call only, and results directly follow the answer with their
    call. A result without one, for example because an edit removed it, is left out.
    """
    result: list[AgentMessage] = []
    used: set[str] = set()
    calls: list[tuple[str, str]] = []
    place = 0
    for message in messages:
        if message["role"] == "system":
            continue
        if message["role"] == "toolResult":
            id_ = message["toolCallId"]
            if call := next((call for call in calls if call[0] == id_), None):
                calls.remove(call)
                message["toolCallId"] = call[1]
                result.insert(place, message)
                place += 1
            continue
        if message["role"] == "assistant":
            before = _call_ids(message)
            message = unique_ids(message, used)
            calls = list(zip(before, _call_ids(message), strict=True))
            place = len(result) + 1
        result.append(message)
    if any(message["role"] == "system" for message in messages):
        result.insert(0, current_system_message(messages))
    return result


def with_user_first(messages: list[Message]) -> list[Message]:
    """The conversation with a note at its start if the assistant would speak first.

    Anthropic refuses that. Blank messages do not count, because they are not sent.
    """
    for message in messages:
        if message["role"] == "assistant":
            system = [
                message for message in messages[:1] if message["role"] == "system"
            ]
            note = _block("(The start of this conversation is not available.)")
            user = _user([note], message["timestamp"])
            return [*system, user, *messages[len(system) :]]
        if message["role"] == "user" and content_text(message["content"]).strip():
            break
    return messages


def _call_ids(answer: AssistantMessage) -> list[str]:
    return [block["id"] for block in answer["content"] if block["type"] == "toolCall"]


def _answer_block(raw: Entry) -> Entry | None:
    match raw.get("type"):
        case "text":
            block = {**raw, "text": _text(raw.get("text"))}
            if not isinstance(raw.get("textSignature"), str):
                block.pop("textSignature", None)
            return block
        case "thinking":
            block = {**raw, "thinking": _text(raw.get("thinking"))}
            if not isinstance(raw.get("thinkingSignature"), str):
                block.pop("thinkingSignature", None)
            return block
        case "toolCall":
            return {
                **raw,
                "id": _text(raw.get("id")),
                "name": _text(raw.get("name")),
                "arguments": _object(raw.get("arguments")),
            }
    return None


_IMAGE = TypeAdapter(ImageContent)


def _blocks(content: object) -> list[Content]:
    """The text and the images, with a note in place of one that a model would refuse."""
    if isinstance(content, str):
        return [_block(content)]
    blocks: list[Content] = []
    for raw in _objects(content):
        if raw.get("type") == "text":
            blocks.append(_block(_text(raw.get("text"))))
        elif raw.get("type") == "image":
            try:
                image = _IMAGE.validate_python(raw)
            except ValidationError:
                blocks.append(_block("(image omitted: it cannot be read)"))
            else:
                data, kind = image["data"], image["mimeType"]
                blocks.append({"type": "image", "data": data, "mimeType": kind})
    return blocks


def _shell_text(raw: Entry) -> str:
    """How pi tells the model about a command that the user ran."""
    output = _text(raw.get("output"))
    text = f"Ran `{_text(raw.get('command'))}`\n"
    text += f"```\n{output}\n```" if output else "(no output)"
    code = raw.get("exitCode")
    if raw.get("cancelled"):
        text += "\n\n(command cancelled)"
    elif code:
        text += f"\n\nCommand exited with code {code}"
    if raw.get("truncated"):
        note = "Output truncated"
        if path := raw.get("fullOutputPath"):
            note += f". Full output: {path}"
        elif error := raw.get("fullOutputError"):
            note += f". Could not save the full output: {error}"
        text += f"\n\n[{note}]"
    return text


def _block(text: str) -> TextContent:
    return {"type": "text", "text": text}


def _imported(kind: str, text: str, timestamp: int) -> CustomMessage:
    """What pi keeps in a role of its own, so that it is not taken for the user's."""
    return {
        "role": "custom",
        "customType": kind,
        "content": [_block(text)],
        "display": True,
        "timestamp": timestamp,
    }


def _user(content: list[Content], timestamp: int) -> UserMessage:
    return {"role": "user", "content": content, "timestamp": timestamp}


def _usage(value: object) -> Usage:
    raw = _object(value)
    cost = _object(raw.get("cost"))
    usage: Usage = {
        "input": _count(raw.get("input")),
        "output": _count(raw.get("output")),
        "cacheRead": _count(raw.get("cacheRead")),
        "cacheWrite": _count(raw.get("cacheWrite")),
        "totalTokens": _count(raw.get("totalTokens")),
        "cost": {
            "input": _number(cost.get("input")),
            "output": _number(cost.get("output")),
            "cacheRead": _number(cost.get("cacheRead")),
            "cacheWrite": _number(cost.get("cacheWrite")),
            "total": _number(cost.get("total")),
        },
    }
    if "reasoning" in raw:
        usage["reasoning"] = _count(raw["reasoning"])
    return usage


def _time(value: object) -> int:
    """An entry's time in the unit of messages."""
    try:
        return int(datetime.fromisoformat(_text(value)).timestamp() * 1000)
    except (ValueError, OverflowError):
        return 0


def _number(value: object) -> float:
    try:
        return value if isinstance(value, int | float) and math.isfinite(value) else 0
    except OverflowError:
        return 0


def _count(value: object) -> int:
    return int(_number(value))


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _object(value: object) -> Entry:
    return value if isinstance(value, dict) else {}


def _objects(value: object) -> list[Entry]:
    return (
        [item for item in value if isinstance(item, dict)]
        if isinstance(value, list)
        else []
    )
