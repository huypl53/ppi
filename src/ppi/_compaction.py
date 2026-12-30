"""Replaces the older part of a long conversation with a summary, by pi's rules.

The file keeps all entries. A new one holds the summary and says where the part begins
that the model still gets word for word.
"""

import asyncio
import itertools
import json
import math
import re
import time
from collections.abc import Mapping
from contextlib import aclosing
from typing import TYPE_CHECKING, Any, cast

from ppi._audit import is_audit
from ppi._context import conversation, current_system_message, projected
from ppi._extensions import CompactionDecision
from ppi._images import image_tokens
from ppi._models import (
    Model,
    compaction_point,
    estimated_tokens,
    images_in,
    input_tokens,
    total_usage,
)
from ppi._session_file import Entry, sent_on_their_own
from ppi._types import (
    AgentMessage,
    CompactionEnd,
    CompactionError,
    CompactionPreparation,
    CompactionReason,
    CompactionResult,
    CompactionSettings,
    Content,
    SessionBeforeCompactEvent,
    SessionFileError,
    SystemMessage,
    ToolCall,
    Usage,
)

if TYPE_CHECKING:
    from ppi._session import AgentSession, Request

MAX_RESULT_LENGTH = 2000
"""How many characters of a tool's result the summary is made from."""

LEAST_BETWEEN = 1000
"""Below this many estimated tokens between two answers, a rate says too little."""

type Removed = tuple[int, int]
"""What `context` handlers took out of a request, by the estimate: the text, which the
provider counts at the rate of the conversation, and the images, which it does not. Either
may be negative if they added."""

SYSTEM_PROMPT = """\
You are a context summarization assistant. Your task is to read a conversation between a \
user and an AI assistant, then produce a structured summary following the exact format \
specified.

Do NOT continue the conversation. Do NOT respond to any questions in the conversation. \
ONLY output the structured summary."""

FIRST_PROMPT = """\
The messages above are a conversation to summarize. Create a structured context \
checkpoint summary that another LLM will use to continue the work.

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers \
different tasks.]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by user]
- [Or "(none)" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, or references needed to continue]
- [Or "(none)" if not applicable]

Keep each section concise. Preserve exact file paths, function names, and error messages.

Rules of evidence:
- Write what a tool result or a file says as a fact, with its source: "orders.csv line \
14 says ...". Write what the assistant concluded, guessed or planned as such: "the \
assistant assumed ...". A conclusion is not a fact because the assistant stated it.
- Where the assistant's conclusion and a later message disagree, the later message wins: \
say what it shows, and name the earlier conclusion as corrected or still open."""

UPDATE_PROMPT = """\
The messages above are NEW conversation messages to incorporate into the existing \
summary provided in <previous-summary> tags.

Update the existing structured summary with new information. RULES:
- KEEP the information of the previous summary that nothing since has contradicted
- ADD new progress, decisions, and context from the new messages
- When a new message contradicts the previous summary, write what the new message \
shows, and say that the earlier statement was wrong or corrected. Do not keep both \
as if both held.
- A conclusion of the assistant is not a fact. Keep facts with their source, and \
conclusions marked as the assistant's, unless a message since has confirmed them
- UPDATE the Progress section: move items from "In Progress" to "Done" when completed
- UPDATE "Next Steps" based on what was accomplished
- PRESERVE exact file paths, function names, and error messages
- If something is no longer relevant, you may remove it

Use this EXACT format:

## Goal
[Preserve existing goals, add new ones if the task expanded]

## Constraints & Preferences
- [Preserve existing, add new ones discovered]

## Progress
### Done
- [x] [Include previously done items AND newly completed items]

### In Progress
- [ ] [Current work - update based on progress]

### Blocked
- [Current blockers - remove if resolved]

## Key Decisions
- **[Decision]**: [Brief rationale] (preserve all previous that still hold, add new)

## Next Steps
1. [Update based on current state]

## Critical Context
- [Preserve important context, add new if needed]

Keep each section concise. Preserve exact file paths, function names, and error messages."""

TURN_PROMPT = """\
The messages above are earlier context from an ongoing conversation. Later messages are \
stored separately and do not need to be reconstructed.

Create a concise checkpoint of the user's request and the progress shown above. This \
checkpoint will be placed before the later messages so the conversation can continue \
with the necessary context.

## Original Request
[What did the user ask for?]

## Progress So Far
- [Key decisions and work completed in these messages]

## Context Needed to Continue
- [Information from these messages needed to understand the later work]

Only summarize information explicitly present above. Do not infer or recreate later \
messages."""


type _Note = tuple[str, Mapping[str, object]]
"""The kind and the fields of an entry of the audit."""


class Cancelled(CompactionError):
    def __init__(self) -> None:
        super().__init__("The compaction was cancelled. The conversation is unchanged.")


class Outage(CompactionError):
    """The request for the summary failed for now, and no retry is left."""


def is_full(
    messages: list[AgentMessage], model: Model, settings: CompactionSettings
) -> bool:
    """Whether to compact before the next answer, if the size of the context is known."""
    return is_past(input_tokens(messages), model, settings)


def is_past(size: int, model: Model, settings: CompactionSettings) -> bool:
    """Whether a request of `size` tokens is past the compaction point."""
    window = model.context_window
    if window is None or not settings["enabled"]:
        return False
    return size > compaction_point(settings, window)


async def compact(
    session: "AgentSession",
    request: "Request",
    reason: CompactionReason,
    *,
    instructions: str | None = None,
    requested: Mapping[str, object] | None = None,
    failed: str | None = None,
) -> CompactionResult | None:
    """Summarize the older part of the conversation. Works inside of a run.

    `requested` tells the audit which extension asked for it. `failed` is the entry of an
    answer that is taken out of the conversation too. Returns
    None if there is nothing to summarize. Until the summary is saved, nothing changes.
    """
    branch = [entry for entry in session._file.branch if entry["id"] != failed]
    settings = session._models.compaction(session._model)
    preparation = prepare(
        branch, session._messages, reason, settings, session._removed_rate()
    )
    if not preparation and reason != "manual":
        return None
    model, spent = session._model, list[Usage]()
    will_retry = reason == "overflow"
    notes: list[_Note] = []
    if requested is not None:
        notes.append(("compaction_requested", requested))
    session._emit({"type": "compaction_start", "reason": reason})
    try:
        if not preparation:
            raise CompactionError(
                "There is nothing to compact: the conversation, or what was added to it "
                "since the last time, is so short that all of it would be kept."
            )
        event: SessionBeforeCompactEvent = {
            "type": "session_before_compact",
            "preparation": preparation,
            "branchEntries": branch,
            "reason": reason,
            "willRetry": will_retry,
        }
        if instructions:
            event["customInstructions"] = instructions
        decision = CompactionDecision()
        if session._extensions.handles("session_before_compact"):
            await session._supervisor.finish(
                session._extensions.before_compact(event, session._context(), decision)
            )
            session._supervisor.check()
        if decision.cancel or session._signal.cancelled:
            raise Cancelled
        if not decision.result:
            notes += [("summary_instructed", note) for note in decision.instructed]
        # The handlers may have added to them.
        instructions = event.get("customInstructions")
        result = decision.result or await _summarize(
            session, request, preparation, instructions, spent
        )
        is_ours = decision.result is None
        result = result.copy()
        # An extension does not choose it, but may keep something else than proposed.
        result.pop("requestEntryId", None)
        if result["firstKeptEntryId"] == preparation["firstKeptEntryId"]:
            if kept_request := preparation.get("requestEntryId"):
                result["requestEntryId"] = kept_request
        _save(session, result, failed, notes, is_from_extension=not is_ours)
    except Exception as failure:  # noqa: BLE001
        error = failure
        usage = total_usage(spent)
        if usage["totalTokens"] and not isinstance(error, SessionFileError):
            try:
                with session._file.together():
                    _record_notes(session, notes)
                    session._append_usage(
                        {
                            "kind": "compaction",
                            "provider": model.provider,
                            "model": model.id,
                            "usage": usage,
                            "note": "without a summary",
                        }
                    )
            except SessionFileError as unsaved:
                error = unsaved
        end: CompactionEnd = {
            "type": "compaction_end",
            "reason": reason,
            "aborted": isinstance(error, Cancelled),
            "willRetry": False,
        }
        if not end["aborted"]:
            end["errorMessage"] = str(error)
        session._emit(end)
        raise error from failure.__cause__
    result = result.copy()
    result["estimatedTokensAfter"] = input_tokens(session._messages)
    await session._notify(
        {
            "type": "session_compact",
            "compactionEntry": session._file.branch[-1],
            "fromExtension": decision.result is not None,
            "reason": reason,
            "willRetry": will_retry,
        }
    )
    session._emit(
        {
            "type": "compaction_end",
            "reason": reason,
            "result": result,
            "aborted": False,
            "willRetry": will_retry,
        }
    )
    session._supervisor.check()
    return result


def prepare(
    branch: list[Entry],
    messages: list[AgentMessage],
    reason: CompactionReason,
    settings: CompactionSettings,
    removed: Mapping[str, Removed | None] | None = None,
) -> CompactionPreparation | None:
    """Choose what to summarize. `messages` is the conversation that the branch holds.
    `removed` is what `context` handlers took out of the request of the answer of each
    entry, by its ID, or None where this process does not know, as after the session was
    continued. Without it, there are no handlers, or nothing was taken out."""
    # Who sent a message of the user is only in the audit, so read it before that is left out.
    sent = sent_on_their_own(branch)
    # They must not move the place where the conversation is cut.
    branch = [entry for entry in branch if not is_audit(entry)]
    # The provider knows better whether it is short enough.
    if reason != "overflow" and branch and branch[-1]["type"] == "compaction":
        return None
    entries: list[tuple[Entry, list[AgentMessage]]] = [
        (entry, list(found)) for entry, found in projected(branch)
    ]
    previous: Mapping[str, object] = {}
    if entries and entries[0][0].get("type") == "compaction":
        previous = entries.pop(0)[0]
    rate = count_rate(entries, removed)
    entries = [
        (entry, [message for message in found if message["role"] != "system"])
        for entry, found in entries
    ]
    sizes = [_size(found, rate) for _, found in entries]
    usual = keep = settings["keepRecentTokens"]
    if reason == "overflow":
        # Unlike in pi. The model may be a small one, and then the usual amount would be
        # the whole conversation.
        settings["keepRecentTokens"] = keep = min(usual, sum(sizes) // 2)
    cut = _cut(entries, sizes, keep, reason)
    if cut is None:
        return None

    # Not only in what the model still gets: an earlier compaction may have had no room.
    whole = projected([entry for entry in branch if entry["type"] != "compaction"])
    request, size = _request(whole, entries[cut][0], sent, rate)
    if size > min(usual // 2, keep):
        # Left to the summary, or it would use up what the compaction frees.
        request = None
    elif request and reason == "overflow":
        # It takes its place out of what is kept, or it may still be too long.
        later = _cut(entries, sizes, keep - size, reason)
        if (
            later is not None
            and _request(whole, entries[later][0], sent, rate)[0] is request
        ):
            cut = later
        elif size > keep // 2:
            request = None

    # A turn of the user that is cut in two gets a summary of its own.
    start = cut
    while start and not _starts_turn(entries[start][1]):
        start -= 1
    if not _starts_turn(entries[start][1]):
        start = cut
    history = [message for _, found in entries[:start] for message in found]
    prefix = [message for _, found in entries[start:cut] for message in found]
    # Nor if the kept request is the only thing that would be summarized.
    kept_id = request["id"] if request else None
    if not any(found for entry, found in entries[:cut] if entry["id"] != kept_id):
        return None

    files: dict[str, set[str]] = {"read": set(), "write": set(), "edit": set()}
    details = previous.get("details")
    if isinstance(details, dict) and not previous.get("fromHook"):
        files["read"] |= _strings(details.get("readFiles"))
        files["edit"] |= _strings(details.get("modifiedFiles"))
    for message in (*history, *prefix):
        for call in _calls(message):
            path = call["arguments"].get("path")
            if call["name"] in files and path and isinstance(path, str):
                files[call["name"]].add(path)
    preparation: CompactionPreparation = {
        "firstKeptEntryId": str(entries[cut][0]["id"]),
        "messagesToSummarize": history,
        "turnPrefixMessages": prefix,
        "isSplitTurn": start != cut,
        "tokensBefore": input_tokens(messages),
        "fileOps": {
            "read": sorted(files["read"]),
            "written": sorted(files["write"]),
            "edited": sorted(files["edit"]),
        },
        "settings": settings,
    }
    summary = previous.get("summary")
    if summary and isinstance(summary, str):
        preparation["previousSummary"] = summary
    if request:
        preparation["requestEntryId"] = str(request["id"])
    return preparation


def _cut(
    entries: list[tuple[Entry, list[AgentMessage]]],
    sizes: list[int],
    keep: int,
    reason: CompactionReason,
) -> int | None:
    """Where the part begins that is kept, or None if it cannot begin anywhere."""
    # Never a tool's result, because the answer with its call has to come before it.
    cuts = [
        index
        for index, (_, found) in enumerate(entries)
        if any(message["role"] != "toolResult" for message in found)
    ]
    if not cuts:
        return None
    cut, kept = cuts[0], 0
    for index in reversed(range(len(entries))):
        kept += sizes[index]
        if sizes[index] and kept >= keep:
            # After an overflow it must get shorter, also if this is one huge message.
            first = index + (reason == "overflow")
            cut = next((place for place in cuts if place >= first), cuts[-1])
            break
    # The provider has refused them after an overflow.
    if reason != "overflow":
        cut = min(cut, _unseen(entries))
    while cut and not entries[cut - 1][1]:
        cut -= 1
    return cut


def _unseen(entries: list[tuple[Entry, list[AgentMessage]]]) -> int:
    """Where the answer is whose tool results the model has yet to get, or the end.

    What an extension adds after them is no answer. Pi would cut there, and the model
    would never see the results. A request of the user begins something new.
    """
    has_results = False
    for index in reversed(range(len(entries))):
        for message in reversed(entries[index][1]):
            if message["role"] == "user":
                return len(entries)
            if message["role"] == "toolResult":
                has_results = True
            elif message["role"] == "assistant" and message["stopReason"] not in (
                "error",
                "aborted",
            ):
                return index if has_results else len(entries)
    return len(entries)


def _request(
    whole: list[tuple[Entry, list[AgentMessage]]],
    first: Entry,
    sent: set[str],
    rate: float,
) -> tuple[Entry | None, int]:
    """The user's request for the part that begins with the entry `first`, and its size.

    Unlike in pi, it is kept, because the summary may not copy a name exactly. It is the
    last message of the user before that part, or None if the part begins with one.
    Neither a `custom` message nor one that an extension sent with `send_user_message` is
    the request, because the user asked for nothing new. Only if the user sent nothing
    does the last one of an extension count.
    """
    cut = next(i for i, (entry, _) in enumerate(whole) if entry["id"] == first["id"])
    asked = [
        (entry, found)
        for entry, found in whole[:cut]
        if any(message["role"] == "user" for message in found)
    ]
    own = [item for item in asked if item[0]["id"] not in sent]
    # Entries without a message, such as a change of the model, can come first.
    begins = next(
        (
            entry["id"] not in sent and message["role"] == "user"
            for entry, found in whole[cut:]
            for message in found
            if message["role"] != "system"
        ),
        False,
    )
    if begins or not asked:
        return None, 0
    entry, found = (own or asked)[-1]
    return entry, _size(found, rate)


def count_rate(
    entries: list[tuple[Entry, list[AgentMessage]]],
    removed: Mapping[str, Removed | None] | None = None,
) -> float:
    """How many tokens the provider counts for each one that ppi estimates.

    Unlike in pi. Four characters are about one token of English, but two of many other
    languages, and the kept part would be twice what `keepRecentTokens` says. The rate
    comes from the growth between two answers, so a hidden prompt or a proxy that reports
    more than was sent falls out of the difference:

        (prompt of the last answer - prompt of the first answer) / estimate between them

    The prompt of an answer is `totalTokens - output`, so reasoning that is not sent
    again does not count. Between is from the first answer on, itself included, up to
    the last answer, itself excluded. Only answers with a usage count, by the same
    provider and model as the last one and without a break: an answer of another model
    ends the row. A usage is one that could be what the provider counted for the turn
    since the answer before: at least half of what ppi estimates for it. A system
    message counts for what it changes. Images are taken out of both sides, at the
    estimate of their own.

    What `context` handlers took out of the two requests is compared too: the provider
    counted the requests without it. The text of it comes off the estimate between them,
    and only the difference, because what they take out of every request alike cancels
    out. The images of it come off what the provider is given credit for, not off the
    estimate, because the rate does not scale them. `removed` says it for the answer of
    each entry, text and images apart. With handlers, only answers whose entry is in it
    count, as long as there are two; if not, or without `removed`, it is taken as
    nothing, so a continued session without handlers keeps its rate.

    The rate is at least 1 and at most 4, and 1 if there are not two such answers or
    the estimate between them is below `LEAST_BETWEEN`.
    """
    answers = _answers(entries, removed)
    if len(answers) < 2 and removed is not None:
        # Not two answers whose `removed` is known: as if nothing was taken out, as
        # without handlers.
        answers = _answers(entries, None)
        removed = None
    if len(answers) < 2:
        return 1.0
    return _rate(entries, answers, removed) or 1.0


def _answers(
    entries: list[tuple[Entry, list[AgentMessage]]],
    removed: Mapping[str, Removed | None] | None,
) -> list[tuple[int, AgentMessage]]:
    """The answers with a usage that could be what the provider counted for the turn
    since the answer before. With `removed`, only those whose entry is in it: what the
    handlers took out of the others is not known."""
    answers = []
    start = 0
    for index, (entry, found) in enumerate(entries):
        for message in found:
            if message["role"] != "assistant":
                continue
            turn = [earlier for _, before in entries[start:index] for earlier in before]
            prompt = _prompt(message)
            known = removed is None or removed.get(entry["id"]) is not None
            if prompt > 0 and known and 2 * prompt >= sum(map(_text, turn)):
                answers.append((index, message))
            start = index + 1
    return answers


def _rate(
    entries: list[tuple[Entry, list[AgentMessage]]],
    answers: list[tuple[int, AgentMessage]],
    removed: Mapping[str, Removed | None] | None,
) -> float | None:
    """The rate from a row of answers, or None if it says too little."""
    last = answers[-1]
    first = last
    # An answer of another provider or model ends the row.
    for answer in reversed(answers[:-1]):
        if _maker(answer[1]) != _maker(last[1]):
            break
        first = answer
    counted = _prompt(last[1]) - _prompt(first[1])
    between = [message for _, found in entries[first[0] : last[0]] for message in found]
    gone = _gone(removed, entries[first[0]][0]), _gone(removed, entries[last[0]][0])
    # Only the images that the provider saw count against the text, so the ones that
    # the handlers took out come off both sides, each at its own estimate.
    counted -= _images(between) - (gone[1][1] - gone[0][1])
    estimate = sum(_growing(entries)[first[0] : last[0]]) - (gone[1][0] - gone[0][0])
    if estimate < LEAST_BETWEEN:
        return None
    return min(4.0, max(1.0, counted / estimate))


def _gone(removed: Mapping[str, Removed | None] | None, entry: Entry) -> Removed:
    """What the handlers took out of the request of an answer, or nothing."""
    return (removed or {}).get(entry["id"]) or (0, 0)


def _growing(entries: list[tuple[Entry, list[AgentMessage]]]) -> list[int]:
    """The estimate of each entry's messages as the context grows. A system message
    counts for what it changes: each run states the whole prompt again, and that adds
    nothing between two answers. A session from elsewhere may state it only after its
    first answer, which the provider counted with a prompt of its own."""
    estimates: list[int] = []
    stated: int | None = None
    answered = False
    for _, found in entries:
        total = 0
        for message in found:
            if message["role"] == "system":
                now = _text(message)
                if stated is not None or not answered:
                    total += max(0, now - (stated or 0))
                stated = now
            else:
                total += _text(message)
                answered |= message["role"] == "assistant"
        estimates.append(total)
    return estimates


def _maker(message: AgentMessage) -> tuple[object, object]:
    return message.get("provider"), message.get("model")


def _prompt(message: AgentMessage) -> int:
    """What the provider counted in the request of an answer. At most 0 is no count."""
    usage = message.get("usage", {})
    return usage.get("totalTokens", 0) - usage.get("output", 0)


def _text(message: AgentMessage) -> int:
    """The estimate of a message without its images."""
    return estimated_tokens(message) - _images([message])


def _images(messages: list[AgentMessage]) -> int:
    """The estimate of the images in the messages, which the rate does not scale."""
    total = 0
    for message in messages:
        content = message["content"]
        if message["role"] in ("user", "toolResult", "custom"):
            total += sum(map(image_tokens, images_in(cast(list[Content], content))))
    return total


def _size(messages: list[AgentMessage], rate: float) -> int:
    """The estimate of messages, their text scaled by the rate and images not."""
    return sum(math.ceil(_text(message) * rate) for message in messages) + _images(
        messages
    )


def _starts_turn(messages: list[AgentMessage]) -> bool:
    return any(message["role"] in ("user", "custom") for message in messages)


def _calls(message: AgentMessage) -> list[ToolCall]:
    if message["role"] != "assistant":
        return []
    return [block for block in message["content"] if block["type"] == "toolCall"]


def _strings(value: object) -> set[str]:
    items = value if isinstance(value, list) else []
    return {item for item in items if isinstance(item, str)}


async def _summarize(
    session: "AgentSession",
    request: "Request",
    preparation: CompactionPreparation,
    instructions: str | None,
    spent: list[Usage],
) -> CompactionResult:
    focus = f"\n\nAdditional focus: {instructions}" if instructions else ""
    files = preparation["fileOps"]
    modified = sorted({*files["written"], *files["edited"]})
    read = [path for path in files["read"] if path not in modified]
    previous = _without_files(
        preparation.get("previousSummary", ""), {*read, *modified}
    )
    history = preparation["messagesToSummarize"]
    prefix = preparation["turnPrefixMessages"]
    if previous and not history:
        # Unlike in pi. A long turn is compacted again and again, and the summary would
        # get one more part each time.
        history, prefix = prefix, []
    parts: list[str] = []
    if history:
        text = f"<conversation>\n{_serialized(history)}\n</conversation>\n\n"
        if previous:
            text += f"<previous-summary>\n{previous}\n</previous-summary>\n\n"
        text += (UPDATE_PROMPT if previous else FIRST_PROMPT) + focus
        parts.append(await _complete(session, request, text, spent))
    elif previous:
        parts.append(previous)
    if prefix:
        text = f"# Conversation\n{_serialized(prefix)}\n\n# Instructions\n{TURN_PROMPT}"
        turn = await _complete(session, request, text + focus, spent)
        parts.append(f"**Turn Context (split turn):**\n\n{turn}")
    summary = "\n\n---\n\n".join(parts)
    for name, paths in (("read-files", read), ("modified-files", modified)):
        if paths:
            summary += f"\n\n<{name}>\n{'\n'.join(paths)}\n</{name}>"
    return {
        "summary": summary,
        "firstKeptEntryId": preparation["firstKeptEntryId"],
        "tokensBefore": preparation["tokensBefore"],
        "usage": total_usage(spent),
        "details": {"readFiles": read, "modifiedFiles": modified},
    }


def _without_files(summary: str, listed: set[str]) -> str:
    """Without the lists of files that the new summary gets anyway.

    The model would copy them, and each summary would hold one more.
    """
    return re.sub(
        r"\n\n<(read|modified)-files>\n(.*?)\n</\1-files>",
        lambda found: "" if listed.issuperset(found[2].split("\n")) else found[0],
        summary,
        flags=re.DOTALL,
    )


def _serialized(messages: list[AgentMessage]) -> str:
    """The conversation as text, so that the model does not go on with it."""
    parts: list[str] = []
    for message in messages:
        if message["role"] == "system":
            continue
        texts = [
            block["text"] for block in message["content"] if block["type"] == "text"
        ]
        if message["role"] == "assistant":
            if texts:
                parts.append(f"[Assistant]: {'\n'.join(texts)}")
            calls = [
                f"{call['name']}({_arguments(call['arguments'])})"
                for call in _calls(message)
            ]
            if calls:
                parts.append(f"[Assistant tool calls]: {'; '.join(calls)}")
        elif text := "".join(texts):
            if message["role"] == "toolResult":
                more = len(text) - MAX_RESULT_LENGTH
                if more > 0:
                    text = (
                        f"{text[:MAX_RESULT_LENGTH]}\n\n"
                        f"[... {more} more characters truncated]"
                    )
                parts.append(f"[Tool result]: {text}")
            else:
                parts.append(f"[User]: {text}")
    return "\n\n".join(parts)


def _arguments(arguments: Mapping[str, object]) -> str:
    return ", ".join(
        f"{name}={json.dumps(value, ensure_ascii=False, separators=(',', ':'))}"
        for name, value in arguments.items()
    )


async def _complete(
    session: "AgentSession", request: "Request", text: str, spent: list[Usage]
) -> str:
    """What the model answers. A brief failure is retried, as for any request."""
    signal, now = session._signal, time.time_ns() // 1_000_000
    system: SystemMessage = {
        "role": "system",
        "content": "",
        "sections": {"": SYSTEM_PROMPT},
        "timestamp": now,
    }
    messages: list[AgentMessage] = [
        {"role": "user", "content": [{"type": "text", "text": text}], "timestamp": now}
    ]
    for attempt in itertools.count():
        if signal.cancelled:
            raise Cancelled
        if attempt:
            session._note(
                "request_retried", request="summary", cause="failed", attempt=attempt
            )
        answer, transient = None, False
        async with aclosing(request(system, messages)) as events:
            async for event in events:
                if event["type"] == "message_end":
                    answer, transient = event["message"], event["transient"]
        assert answer
        assert answer["role"] == "assistant"
        spent.append(answer["usage"])
        if answer["stopReason"] == "aborted":
            # The end of the event loop cancels us too.
            signal._set()
            raise Cancelled
        if not (transient and attempt < session._max_retries()):
            break
        try:
            await asyncio.sleep(session._retry_seconds(attempt + 1))
        except asyncio.CancelledError:
            signal._set()
            raise Cancelled from None
    if answer["stopReason"] == "error":
        failure = Outage if transient else CompactionError
        raise failure(
            f"The conversation could not be summarized. {answer.get('errorMessage')}"
        )
    summary = "\n".join(
        block["text"] for block in answer["content"] if block["type"] == "text"
    )
    if answer["stopReason"] == "length":
        problem = "the summary was cut off at the output limit of the model"
    elif _calls(answer):
        problem = "the model called a tool instead"
    elif not summary.strip():
        problem = "the model answered with an empty summary"
    else:
        return summary
    raise CompactionError(
        f"The conversation could not be summarized: {problem}. Try again, or choose "
        "another model."
    )


def _record_notes(session: "AgentSession", notes: list[_Note]) -> None:
    """Together with what came of it, so that it cannot seem to belong to a later one."""
    for kind, fields in notes:
        session._save_note(kind, fields, save=False)


def _save(
    session: "AgentSession",
    result: CompactionResult,
    failed: str | None,
    notes: list[_Note],
    *,
    is_from_extension: bool,
) -> None:
    fields: dict[str, Any] = {
        name: value for name, value in result.items() if name != "estimatedTokensAfter"
    }
    fields["fromHook"] = is_from_extension
    if any(message["role"] == "system" for message in session._messages):
        # What follows builds on it, because the earlier ones are left out.
        fields["systemMessage"] = {
            **current_system_message(session._messages),
            "timestamp": time.time_ns() // 1_000_000,
        }
    with session._file.together():
        if failed:
            session._file.append(
                "context_edit", save=False, targetId=failed, replacement=None
            )
        _record_notes(session, notes)
        session._file.append("compaction", **fields)
    session._messages = conversation(session._file.branch)
    if usage := result.get("usage"):
        session._usage = total_usage([session._usage, usage])
