"""Turns the entries of a session file into the events that the page shows, in order."""

import json
import math
from collections import defaultdict
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal, NotRequired, TypedDict

type Json = dict[str, object]

AUDIT = {
    "extensions_loaded": "These extensions are active from here on",
    "extensions_removed": "No extension is active from here on, because a reload failed: {error}",
    "tool_input_changed": "{who} changed the input of a call of {toolName}",
    "changed_input_ran": "A call of {toolName} was about to run with this changed input",
    "tool_blocked": "{who} blocked a call of {toolName}",
    "tool_result_patched": "{who} changed the result of a call of {toolName}",
    "message_replaced": "{who} replaced the next message with the role {role}",
    "input_rewritten": "{who} changed what the user wrote",
    "input_handled": "{who} took care of what the user wrote, so the agent did not see it",
    "context_changed": "{who} changed the messages that the model gets",
    "request_changed": "{who} changed the request",
    "system_prompt_changed": "{who} changed the system prompt",
    "user_message_sent": "{who} wrote the message {entryId}, not the user",
    "model_changed": "{who} chose the next model",
    "thinking_level_changed": "{who} chose the next thinking level",
    "active_tools_changed": "{who} turned tools on or off",
    "compaction_requested": "{who} asked for the compaction that follows",
    "compaction_cancelled": "{who} prevented a compaction",
    "summary_replaced": "{who} wrote the summary",
    "handler_failed": "{who} failed: {error}",
    "dialog": "{who} asked: {question} ({outcome})",
    "run_aborted": "The run was stopped",
    "request_retried": "The request was sent again: attempt {attempt}, cause: {cause}",
}
"""What each kind of audit entry says. Another one is shown with its name."""


class Event(TypedDict):
    id: str
    kind: Literal["user", "assistant", "system", "marker"]
    ts: object
    blocks: list[Json]
    """As pi's format has them. A `toolCall` also has its `result`, a whole message."""
    label: NotRequired[str]
    model: NotRequired[object]
    usage: NotRequired[object]
    stopReason: NotRequired[object]
    error: NotRequired[object]
    inactive: NotRequired[bool]
    """Whether the conversation went on from an earlier entry, without this one."""


class Trace(TypedDict):
    id: object
    path: str
    cwd: object
    title: str | None
    events: list[Event]
    usage: dict[str, float]
    warnings: list[str]


def read_trace(path: Path) -> bytes:
    """As JSON for the page."""
    return json.dumps(to_trace(path)).encode()


def first_message(path: Path) -> tuple[str, str]:
    """The ID of a session and what the user said first.

    It reads no further than that, because a file can be large. Raises a ValueError if it
    is no session.
    """
    id_ = None
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            entry = _dict(json.loads(line))
            if id_ is None:
                if entry.get("type") != "session":
                    break
                id_ = str(entry.get("id"))
            message = _dict(entry.get("message"))
            if message.get("role") == "user":
                texts = [
                    f"[image: {block.get('mimeType')}]"
                    if block.get("type") == "image"
                    else block.get("text")
                    for block in _blocks(message.get("content"))
                ]
                return id_, "\n".join(text for text in texts if isinstance(text, str))
    if id_ is None:
        raise ValueError(f"{path} is not a session")
    return id_, "(no messages)"


def to_trace(path: Path) -> Trace:
    warnings: list[str] = []
    header: Json = {}
    events: list[Event] = []
    parents: dict[str, str | None] = {}
    answers: dict[str, list[Json]] = {}
    """The calls of each answer of the model, by its entry."""
    usage: dict[str, float] = defaultdict(float)
    name = last = None
    for entry in _entries(path, warnings):
        if entry.get("type") == "session":
            header = header or entry
            continue
        id_ = str(entry.get("id"))
        while id_ in parents:  # Only in a damaged file, or one of pi's first versions.
            id_ += "+"
        parent = entry.get("parentId", last)
        is_known = parent is None or (isinstance(parent, str) and parent in parents)
        parents[id_] = parent if is_known else last
        last = id_
        if entry.get("type") == "session_info":
            name = entry.get("name")
        message = _dict(entry.get("message"))
        _add_usage(usage, message.get("usage") or entry.get("usage"))
        if message.get("role") == "toolResult":
            result = {**message, "ts": entry.get("timestamp")}
            if call := _open_call(message.get("toolCallId"), id_, parents, answers):
                call["result"] = result
                continue
            warnings.append(f"The result {id_} belongs to no call.")
        event = _event(id_, entry, message)
        events.append(event)
        if event["kind"] == "assistant":
            answers[id_] = [b for b in event["blocks"] if b.get("type") == "toolCall"]
    active = set()
    while last is not None and last not in active:
        active.add(last)
        last = parents[last]
    for event in events:
        if event["id"] not in active:
            event["inactive"] = True
    return {
        "id": header.get("id"),
        "path": str(path),
        "cwd": header.get("cwd"),
        "title": name if isinstance(name, str) else None,
        "events": events,
        "usage": usage,
        "warnings": warnings,
    }


def _entries(path: Path, warnings: list[str]) -> list[Json]:
    entries = []
    lines = path.read_bytes().split(b"\n")
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line, parse_constant=str, parse_float=_number)
        except (ValueError, RecursionError):
            entry = None
        if isinstance(entry, dict):
            entries.append(entry)
        # The last line can be one that ppi is just writing.
        elif number < len(lines):
            warnings.append(f"Line {number} cannot be read.")
    return entries


def _number(text: str) -> float | str:
    """NaN, and what 1e999 is read as, are no JSON for a browser."""
    return number if math.isfinite(number := float(text)) else text


def _open_call(
    call_id: object,
    id_: str,
    parents: dict[str, str | None],
    answers: dict[str, list[Json]],
) -> Json | None:
    """In the answer right before the result, because IDs can repeat."""
    above = parents[id_]
    while above is not None and above not in answers:
        above = parents[above]
    calls = answers[above] if above else []
    return next(
        (c for c in calls if c.get("id") == call_id and "result" not in c), None
    )


def _event(id_: str, entry: Json, message: Json) -> Event:
    event: Event = {
        "id": id_,
        "kind": "marker",
        "ts": entry.get("timestamp"),
        "blocks": [],
    }
    kind, role = str(entry.get("type")), message.get("role")
    if kind == "custom_message" or role == "custom":
        event["kind"] = "user"
        event["label"] = f"From {(message or entry).get('customType')}"
        event["blocks"] = _blocks((message or entry).get("content"))
    elif role == "user":
        event["kind"] = "user"
        event["blocks"] = _blocks(message.get("content"))
    elif role == "assistant":
        event["kind"] = "assistant"
        event["blocks"] = _blocks(message.get("content"))
        event["model"] = message.get("model")
        event["usage"] = message.get("usage")
        event["stopReason"] = message.get("stopReason")
        event["error"] = message.get("errorMessage")
    elif role == "system":
        event["kind"] = "system"
        event["blocks"] = _system_blocks(message)
    else:
        label, text = _marker(str(role or kind), entry)
        event["label"] = label
        event["blocks"] = _blocks(text)
        event["usage"] = entry.get("usage")
        if label in ("audit", "other"):
            event["blocks"].append({"type": "data", "data": entry.get("data", entry)})
    return event


def _marker(kind: str, entry: Json) -> tuple[str, str]:
    """The label and the text of an entry that is no message."""
    data = _dict(entry.get("data"))
    match kind:
        case "custom" if entry.get("customType") == "ppi.audit":
            return "audit", _audit_text(data)
        case "custom":
            return "other", f"Data of {entry.get('customType')}"
        case "model_change":
            return "model", f"{entry.get('provider')}/{entry.get('modelId')}"
        case "thinking_level_change":
            return "thinking", str(entry.get("thinkingLevel"))
        case "session_info":
            return "name", str(entry.get("name") or "(none)")
        case "usage":
            used = f"{entry.get('provider')}/{entry.get('model')}"
            return "usage", f"{used} was used for: {entry.get('kind')}"
        case "compaction":
            before = f"{entry.get('tokensBefore')} tokens before"
            return "compaction", f"{before}, summary:\n{entry.get('summary')}"
        case "branch_summary":
            return "branch", f"Summary of another branch:\n{entry.get('summary')}"
        case "context_edit" if entry.get("replacement") is None:
            return "context", f"The model no longer gets {entry.get('targetId')}"
    return "other", kind


def _extension_name(name: object) -> object:
    """The file or package directory name when an extension is a path."""
    if not isinstance(name, str) or not name:
        return name
    is_win_drive = (
        len(name) >= 3
        and name[0].isalpha()
        and name[1] == ":"
        and name[2] in ("/", "\\")
    )
    if is_win_drive or "\\" in name:
        if not is_win_drive:
            if ":" in name.split("\\", 1)[0]:
                return name
            if not (
                name.startswith(("\\", ".\\", "..\\", "~\\")) or name.endswith(".py")
            ):
                return name
        path: PurePosixPath | PureWindowsPath = PureWindowsPath(name)
    elif "/" in name:
        if ":" in name.split("/", 1)[0]:
            return name
        if not (name.startswith(("/", "./", "../", "~/")) or name.endswith(".py")):
            return name
        path = PurePosixPath(name)
    else:
        return name
    special = ("", ".", "..", "~")
    if path.name == "__init__.py" and path.parent.name not in special:
        return path.parent.name
    return path.name if path.name not in special else name


def _audit_text(data: Json) -> str:
    kind = str(data.get("kind"))
    by = "the parent session" if data.get("by") == "parent" else "an extension"
    fields = defaultdict(lambda: "?", data)
    fields["who"] = _extension_name(data.get("extension")) or by
    if kind == "dialog":
        texts = [str(data[key]) for key in ("title", "message") if data.get(key)]
        fields["question"] = " ".join(texts) or "(the text is left out)"
        if "answer" in data:
            answer = json.dumps(data["answer"], ensure_ascii=False)
            fields["outcome"] = f"{data.get('outcome')}: {answer}"
        elif "choice" in data:
            fields["outcome"] = f"{data.get('outcome')}: option {data['choice']}"
    # A kind that is not known is a text of the file, and no template.
    text = AUDIT[kind].format_map(fields) if kind in AUDIT else kind
    if kind == "run_aborted":
        if data.get("extension") or data.get("by"):
            text += f" by {fields['who']}"
        elif data.get("error"):
            text += f" by an error: {data['error']}"
    return text[0].upper() + text[1:] if text.startswith(by) else text


def _system_blocks(message: Json) -> list[Json]:
    blocks = _blocks(message.get("content"))
    for name, text in _dict(message.get("sections")).items():
        blocks += _blocks(f"[{name}]\n{'(removed)' if text is None else text}")
    for key, title in (
        ("toolsAdded", "Tools added"),
        ("toolsRemoved", "Tools removed"),
    ):
        if tools := message.get(key):
            blocks += [{"type": "text", "text": f"[{title}]"}]
            blocks += [{"type": "data", "data": tools}]
    return blocks


def _blocks(content: object) -> list[Json]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    items = content if isinstance(content, list) else []
    return [item for item in items if isinstance(item, dict)]


def _add_usage(total: dict[str, float], usage: object) -> None:
    counts = _dict(usage)
    cost = _dict(counts.get("cost")).get("total")
    for name in ("input", "output", "cacheRead", "cacheWrite", "cost"):
        count = cost if name == "cost" else counts.get(name)
        total[name] += count if isinstance(count, (int, float)) else 0


def _dict(value: object) -> Json:
    return value if isinstance(value, dict) else {}
