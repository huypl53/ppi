"""A todo list for work with several steps, and reminders when the model forgets it.

The session holds the list, in the details of the last result of the tool. What the model
is told counts, so the list is read from the results as they were saved, and not when the
tool runs: another extension may have changed or replaced them. Only
an update that follows another call in the same reply starts from what that one made.
"""

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TypedDict, TypeGuard

from ppi import (
    AgentEndEvent,
    AgentMessage,
    AgentSettled,
    AssistantMessage,
    BeforeAgentStartEvent,
    ExtensionAPI,
    ExtensionContext,
    InputEvent,
    NewCustomMessage,
    SessionCompactEvent,
    SessionStartEvent,
    SettingsError,
    ToolContext,
    ToolExecutionEnd,
    ToolResult,
    TurnEndEvent,
)

SETTING = "todoReminders"
STATUSES = ("pending", "in_progress", "blocked", "done", "dropped")
UNFINISHED = ("pending", "in_progress", "blocked")
WORK = ("bash", "edit", "write")

WORK_LIMIT = 12
"""How many successful calls of these tools go by before a reminder."""
MAX_STALE = 2
MAX_STOPS = 3
"""How often, for each prompt."""

MAX_SHOWN = 20
MAX_LENGTH = 200
"""Of the items in a reminder, how many and how much of each. The list stays as it is."""
MAX_NOTES = 20
"""How many finished items with a note are repeated after a compaction."""

SKIPPED = ("Ps", "Pe", "Pi", "Pf", "So", "Sk")
"""The Unicode categories of brackets, quotes and emoji."""

NOTE = {"type": "string", "description": "One line with what came of the item"}

DESCRIPTION = """\
Keep the todo list of the current work. Make the list with todos, or add items with add. \
Change single items with update, such as {"update": [{"id": 1, "status": "done"}, \
{"id": 2, "status": "in_progress"}]}: id is the number of the item, from 1. An item \
of update can also have text, which rewords it, and note, one line with what came of \
it. The result shows the unfinished items, also if update and add are empty. Dropped is \
for a step that is no longer needed, and not for one that is hard: that is blocked. Use \
the status blocked for what you cannot finish without the user or something else."""
GUIDELINES = [
    "Use todo to plan work that takes three or more separate steps. Do not use it for "
    "questions and small changes",
    "When you start or finish a step, call todo with update, and not with the whole list "
    "again. Set an item to done only once it really is",
    "When a step is done, give its note: the result, and where the proof is, such as a "
    "file path",
    "Send todo in the same reply as the next tool call of the work, not alone",
]
PARAMETERS = {
    "type": "object",
    "properties": {
        "todos": {
            "type": "array",
            "description": "The whole list, also the done items. Only for a new list, or "
            "to remove items or change their order",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "minLength": 1},
                    "status": {"type": "string", "enum": list(STATUSES)},
                    "note": NOTE,
                },
                "required": ["text", "status"],
            },
        },
        "update": {
            "type": "array",
            "description": "Only the items that change",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer", "minimum": 1},
                    "status": {"type": "string", "enum": list(STATUSES)},
                    "text": {"type": "string", "minLength": 1},
                    "note": NOTE,
                },
                "required": ["id"],
            },
        },
        "add": {
            "type": "array",
            "description": "New items, which come at the end of the list unless after "
            "names the item they belong behind",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "minLength": 1},
                    "status": {"type": "string", "enum": list(STATUSES)},
                    "note": NOTE,
                    "after": {"type": "integer", "minimum": 1},
                },
                "required": ["text"],
            },
        },
    },
    # Exactly one of todos, or update and add. The tool checks that, because some
    # providers refuse a schema with oneOf at the top.
}

# The model reads these as if the user had sent them, so they say who did.
NO_LIST = """\
[Automatic reminder from the todo tool, not from the user]
You have done a lot for this prompt without a todo list. If several steps are left, write \
them down with todo. Otherwise just go on."""
STALE = """\
[Automatic reminder from the todo tool, not from the user]
The todo list has not been updated for a while. Unfinished:
{items}
If that is no longer right, update it with todo. Otherwise just go on."""
STOPPED = """\
[Automatic reminder from the todo tool, not from the user]
You stopped, but the todo list still has:
{items}
Go on with what the user still wants. If an item is already finished or no longer needed, \
update the list. If you cannot go on, set it to blocked and tell the user what you need. \
Do not add work that nobody asked for."""
COMPACTED = """\
[Automatic note from the todo tool, not from the user]
The conversation was summarized. The todo list still has:
{items}"""
FINISHED = "Finished, with what came of it:"


class Item(TypedDict, total=False):
    text: str
    status: str
    note: str
    """One line with what came of the item."""
    after: int
    """The number of the item this one is shown behind. Its own number is its place."""


@dataclass
class Prompt:
    """What happened since the last prompt of the user."""

    work: int = 0
    """Successful calls since the list was updated, or since the last reminder of it."""
    has_list: bool = False
    is_told_to_plan: bool = False
    stale: int = 0
    stops: int = 0
    is_waiting: bool = False
    """Whether the last stop reminder has led to nothing yet."""
    is_ignored: bool = False
    """Whether a stop reminder led to no tool call."""


def extension(pi: ExtensionAPI) -> None:
    items: list[Item] = []
    prompt = Prompt()
    is_from_user = True
    reminds = pi.get_settings().get(SETTING, True)
    latest: list[Item] | None = None
    """What the last call of this reply made. Its result is not saved yet."""
    if not isinstance(reminds, bool):
        raise SettingsError(
            f'"{SETTING}" in the settings must be true or false, not {reminds!r}.'
        )

    @pi.register_tool(
        name="todo",
        description=DESCRIPTION,
        parameters=PARAMETERS,
        prompt_snippet="Keep a list of the steps of longer work",
        prompt_guidelines=GUIDELINES,
    )
    async def _(arguments: dict[str, object], _: ToolContext) -> ToolResult:
        # The calls of a reply start in their order, and nothing here waits, so each one
        # sees what those before it made.
        nonlocal latest
        base = items if latest is None else latest
        if "todos" in arguments and ("update" in arguments or "add" in arguments):
            raise ValueError(
                "Send either todos with the whole list, or update or add with the items "
                "to change or add, not both. The list has not changed."
            )
        new: list[Item] | None
        if "todos" in arguments:
            # The whole list says the order itself, so no item keeps an `after`.
            new = read({**arguments, "todos": without_after(arguments["todos"])})
            if new is None:
                raise ValueError(
                    "An item of todos is not valid: each needs a text with a letter or a "
                    "sign, and a status. The list has not changed. Send all items again."
                )
            new = keep_notes(base, new)
            # The model has just written the items.
            lines = [progress(new)]
        elif "update" in arguments or "add" in arguments:
            # Nothing of a call that is wrong is kept, so the new list is made first.
            changes = arguments.get("update", [])
            if not base and changes:
                raise ValueError(
                    "There is no todo list yet, so there is no item to update. Send all "
                    "items with todos, or the new ones with add. The list has not changed."
                )
            made = updated(base, changes)
            made = added(made, arguments.get("add", []))
            if not made:
                raise ValueError(
                    "There is no todo list yet. Send all items with todos, or the new "
                    "ones with add. The list has not changed."
                )
            new = made
            lines = [progress(new), *map(describe, shown(new, UNFINISHED))]
        else:
            raise ValueError(
                "Send either todos with the whole list, or update or add with the "
                "items to change or add. The list has not changed."
            )
        latest = new
        return {
            "content": [{"type": "text", "text": "\n".join(lines)}],
            "details": {"todos": new},
        }

    @pi.register_command("todos")
    def _(_: str, ctx: ExtensionContext) -> None:
        """Show the todo list"""
        restore(ctx)
        if not is_ours():
            ctx.ui.notify(
                "There is no todo list, because the todo tool is that of another "
                "extension, or --tools or --no-tools leaves it out."
            )
        elif items:
            ctx.ui.notify("\n".join([*map(describe, shown(items)), progress(items)]))
        else:
            ctx.ui.notify("The todo list is empty.")

    def restore(ctx: ExtensionContext) -> None:
        """Read the list from the session, and show its progress."""
        nonlocal items
        items = []
        for entry in reversed(ctx.session.get_branch()):
            match entry:
                case {
                    "type": "message",
                    "message": {
                        "role": "toolResult",
                        "toolName": "todo",
                        "isError": False,
                        **result,
                    },
                }:
                    items = read(result.get("details")) or []
                    break
        show_status(ctx)

    @pi.on("session_start")
    def _(_: SessionStartEvent, ctx: ExtensionContext) -> None:
        restore(ctx)

    @pi.on("input")
    def _(event: InputEvent, _: ExtensionContext) -> None:
        nonlocal is_from_user
        is_from_user = event["source"] == "interactive"

    @pi.on("before_agent_start")
    def _(event: BeforeAgentStartEvent, ctx: ExtensionContext) -> None:
        nonlocal prompt, latest
        latest = None
        # Work that an extension starts gets no new reminders, or two extensions could
        # keep each other going for ever.
        if event["messageType"] == "user" and is_from_user:
            prompt = Prompt()
        # `turn_end` does not come if a handler before it is given up after an interrupt.
        restore(ctx)

    @pi.on("tool_execution_end")
    def _(event: ToolExecutionEnd, ctx: ExtensionContext) -> None:
        # Shown at once, and also if `turn_end` does not come.
        nonlocal items
        if event["toolName"] == "todo" and not event["isError"]:
            items = read(event["result"].get("details")) or []
            show_status(ctx)

    @pi.on("turn_end")
    def _(event: TurnEndEvent, ctx: ExtensionContext) -> None:
        nonlocal items, latest
        latest = None
        results = event["toolResults"]
        if pi.clear_queue() and prompt.is_waiting:
            # The agent went on without the stop reminder, which may be out of date now.
            # One that is left from an earlier prompt was not counted in this one.
            prompt.stops -= 1
            prompt.is_waiting = False
        # The request can be sent again after an answer that failed or was cut off.
        is_complete = event["message"].get("stopReason") == "stop"
        if prompt.is_waiting and (results or is_complete):
            prompt.is_waiting = False
            prompt.is_ignored = not results
        for result in results:
            if result["isError"]:
                continue
            if result["toolName"] == "todo":
                items = read(result.get("details")) or []
                prompt.has_list, prompt.work = True, 0
            elif result["toolName"] in WORK:
                prompt.work += 1
        show_status(ctx)
        if not results or prompt.work < WORK_LIMIT or not may_remind(ctx):
            return
        if unfinished := shown(items, UNFINISHED):
            if prompt.stale < MAX_STALE:
                prompt.stale += 1
                prompt.work = 0
                add(STALE, unfinished)
        elif not prompt.has_list and not prompt.is_told_to_plan:
            prompt.is_told_to_plan = True
            add(NO_LIST)

    @pi.on("agent_end")
    def _(event: AgentEndEvent, ctx: ExtensionContext) -> None:
        left = shown(items, ("pending", "in_progress"))
        answers = [m for m in event["messages"] if m["role"] == "assistant"]
        if (
            left
            and answers
            and has_answered(answers[-1])
            and not is_question(answers[-1])
            and prompt.stops < MAX_STOPS
            and not prompt.is_waiting
            and not prompt.is_ignored
            and may_remind(ctx)
        ):
            prompt.stops += 1
            prompt.is_waiting = True
            pi.send_message(message(STOPPED, left), deliver_as="followUp")

    @pi.on("agent_settled")
    def _(_: AgentSettled, __: ExtensionContext) -> None:
        # After an interrupt, a reminder would wait for the next prompt.
        pi.clear_queue()

    @pi.on("session_compact")
    def _(_: SessionCompactEvent, __: ExtensionContext) -> None:
        unfinished = shown(items, UNFINISHED)
        if unfinished and is_usable():
            # The finished items with a note, the last ones, because they are what the
            # work came to. The unfinished ones come first, as ever.
            notes = [
                (number, item)
                for number, item in shown(items, ("done",))
                if item.get("note")
            ][-MAX_NOTES:]
            tail = f"\n{FINISHED}\n{shorten(notes)}" if notes else ""
            add(COMPACTED + tail, unfinished)

    def is_ours() -> bool:
        return any(
            tool.name == "todo" and tool.extension == pi.name
            for tool in pi.get_all_tools()
        )

    def is_usable() -> bool:
        return is_ours() and "todo" in pi.get_active_tools()

    def may_remind(ctx: ExtensionContext) -> bool:
        return reminds and not ctx.signal.cancelled and is_usable()

    def add(text: str, about: Iterable[tuple[int, Item]] = ()) -> None:
        """For the next request, without making the agent go on."""
        pi.send_message(message(text, about), trigger_turn=False)

    def message(text: str, about: Iterable[tuple[int, Item]]) -> NewCustomMessage:
        content = text.format(items=shorten(list(about)))
        return {"customType": pi.name, "content": content, "display": True}

    def show_status(ctx: ExtensionContext) -> None:
        text = f"Todo {progress(items)}" if items and is_ours() else None
        ctx.ui.set_status("todo", text)


def read(details: object) -> list[Item] | None:
    """The list in the input or the result of the tool, or None if it is not a valid one.

    A result can come from another version, another extension or a session of pi.
    """
    match details:
        case {"todos": list(given)}:
            pass
        case _:
            return None
    items: list[Item] = []
    for item in given:
        match item:
            case {"text": str(text), "status": str(status)} if (
                status in STATUSES and is_text(text)
            ):
                # On one line, so that a text cannot look like several items.
                new: Item = {"text": " ".join(text.split()), "status": status}
            case _:
                return None
        if note := one_line(item.get("note")):
            new["note"] = note
        match item.get("after"):
            case int(after) | float(after) if after >= 1:
                new["after"] = int(after)
            case None:
                pass
            case _:
                return None
        items.append(new)
    return items


def without_after(given: object) -> object:
    """The items of a whole list, without the `after` of any of them."""
    if not isinstance(given, list):
        return given
    return [
        {key: value for key, value in item.items() if key != "after"}
        if isinstance(item, dict)
        else item
        for item in given
    ]


def one_line(text: object) -> str | None:
    """The note on one line, or None if it is empty or not a string."""
    if not isinstance(text, str):
        return None
    return " ".join(text.split())


def is_text(text: str) -> bool:
    """Whether a text has a letter or a sign, and not only white space or the invisible."""
    return any(unicodedata.category(char)[0] not in "ZC" for char in text)


def shown(
    items: list[Item], statuses: Iterable[str] = STATUSES
) -> list[tuple[int, Item]]:
    """The items with one of the statuses, in the order they are shown in.

    That is the order of the list, with each item that has `after` right behind the item
    it names, behind those that were put there earlier. The number is the place in the
    whole list, which never changes.
    """
    wanted = {number for number, _ in numbered(items, statuses)}
    # The order of the list, with each item that has `after` right behind the item it
    # names, behind those that were put there earlier. An anchor always has the smaller
    # number: `add` only takes one that exists or comes earlier in the same `add`.
    behind: dict[int, list[int]] = {}
    order: list[int] = []
    for number, item in numbered(items):
        if number not in wanted:
            continue
        after = item.get("after")
        if after in wanted:
            behind.setdefault(after, []).append(number)
        else:
            order.append(number)
    placed: list[int] = []

    def with_behind(number: int) -> None:
        placed.append(number)
        for other in behind.get(number, []):
            with_behind(other)

    for number in order:
        with_behind(number)
    return [(number, items[number - 1]) for number in placed]


def keep_notes(old: list[Item], new: list[Item]) -> list[Item]:
    """The new list with the note of each item whose text is that of an old one.

    A model that sends the whole list again often leaves the notes out. Without this,
    they would be lost without a word.
    """
    notes: dict[str, str] = {}
    for item in old:
        if item.get("note"):
            notes.setdefault(item["text"], item["note"])
    return [
        {**item, "note": notes[item["text"]]}
        if item.get("note") is None and item["text"] in notes
        else item
        for item in new
    ]


def updated(items: list[Item], changes: object) -> list[Item]:
    """The list with items changed. Raises ValueError if a change does not fit it."""
    new = dict(numbered(items))
    changed: set[int] = set()
    if not isinstance(changes, list):
        raise ValueError(
            "update must be a list of items, each with an id and at least one of status, "
            "text and note. The list has not changed."
        )
    for change in changes:
        match change:
            # JSON Schema takes 3.0 for an integer, too.
            case {"id": int(id_) | float(id_), **fields}:
                number = int(id_)
            case _:
                raise ValueError(
                    "Each item of update needs an id and at least one of status, text "
                    "and note. The list has not changed."
                )
        if number not in new:
            # A new step sent as an update is the mistake behind this: say the way out.
            how = (
                ' To add a step, send add with its text, such as {"add": [{"text": '
                '"Run the suite"}]}; add gives it the next number itself.'
                if "text" in fields
                else ""
            )
            raise ValueError(
                f"There is no item {number}, only 1 to {len(items)}.{how} The list has "
                "not changed."
            )
        if number in changed:
            raise ValueError(
                f"Item {number} is there twice in update. The list has not changed."
            )
        if not fields or not set(fields) <= {"status", "text", "note"}:
            raise ValueError(
                f"Item {number} of update has {', '.join(map(str, fields)) or 'nothing'}"
                ", but changes only status, text and note. Send at least one of them, "
                'such as {"id": 2, "status": "done"}. The list has not changed.'
            )
        item: Item = {**new[number]}
        status = fields.get("status")
        if "status" in fields:
            if status not in STATUSES:
                raise ValueError(
                    f"Item {number} of update has status {status!r}, but a status is "
                    f"{', '.join(STATUSES[:-1])} or {STATUSES[-1]}. The list has not "
                    "changed."
                )
            item["status"] = str(status)
        if "text" in fields:
            text = fields["text"]
            if not isinstance(text, str) or not is_text(text):
                raise ValueError(
                    f"Item {number} of update has an empty text. Send a text with a letter "
                    "or a sign, or leave text out. The list has not changed."
                )
            # `is_text` has seen a letter or a sign, so this is not empty.
            item["text"] = one_line(text) or text
        if "note" in fields:
            note = one_line(fields["note"])
            # An empty note takes the note away.
            if note:
                item["note"] = note
            else:
                item.pop("note", None)
        changed.add(number)
        new[number] = item
    return list(new.values())


def added(items: list[Item], new: object) -> list[Item]:
    """The list with new items at the end, each with its number after the last one.

    Raises ValueError if an item does not fit it. Without a list yet, `add` makes one.
    """
    if not isinstance(new, list):
        raise ValueError(
            "add must be a list of items, each with a text. The list has not changed."
        )
    known = {number for number, _ in numbered(items)}
    made: list[Item] = []
    for item in new:
        match item:
            case {"text": str(text), **more} if is_text(text):
                pass
            case _:
                raise ValueError(
                    "Each item of add needs a text with a letter or a sign, such as "
                    '{"text": "Run the suite"}. The list has not changed.'
                )
        if not set(more) <= {"status", "note", "after"}:
            raise ValueError(
                f"An item of add has {', '.join(map(str, more))}, but takes only text, "
                "status, note and after. The list has not changed."
            )
        status = more.get("status", "pending")
        if status not in STATUSES:
            raise ValueError(
                f"An item of add has status {status!r}, but a status is "
                f"{', '.join(STATUSES[:-1])} or {STATUSES[-1]}. The list has not changed."
            )
        made_item: Item = {"text": one_line(text) or text, "status": str(status)}
        if note := one_line(more.get("note")):
            made_item["note"] = note
        if "after" in more:
            after = more["after"]
            # JSON Schema takes 3.0 for an integer, too.
            after_number = (
                int(after)
                if isinstance(after, (int, float)) and not isinstance(after, bool)
                else -1
            )
            # It names an item that exists, or one that comes earlier in the same add.
            if after_number < 1 or after_number not in known | {
                len(items) + i + 1 for i in range(len(made))
            }:
                raise ValueError(
                    f"An item of add has after {after!r}, but there is no item with "
                    f"that number. Send after with the number of an item, or leave it "
                    "out to add at the end. The list has not changed."
                )
            made_item["after"] = after_number
        made.append(made_item)
    return [*items, *made]


def numbered(
    items: list[Item], statuses: Iterable[str] = STATUSES
) -> list[tuple[int, Item]]:
    """Those with one of the statuses, each with its place in the whole list."""
    return [
        (number, item)
        for number, item in enumerate(items, 1)
        if item["status"] in statuses
    ]


def describe(numbered_item: tuple[int, Item]) -> str:
    number, item = numbered_item
    status = item["status"]
    mark = "x" if status == "done" else "-" if status == "dropped" else " "
    state = f" ({status})" if status in ("in_progress", "blocked", "dropped") else ""
    note = f" — {item['note']}" if item.get("note") else ""
    return f"{number}. [{mark}] {item['text']}{state}{note}"


def progress(items: list[Item]) -> str:
    """How much is done, and what the model works on. A dropped item is in neither."""
    counted = [item for item in items if item["status"] != "dropped"]
    done = sum(item["status"] == "done" for item in counted)
    now = next((i["text"] for i in counted if i["status"] == "in_progress"), "")
    now = f": {now[:59]}…" if len(now) > 60 else now and f": {now}"
    return f"{done}/{len(counted)} done{now}"


def shorten(items: list[tuple[int, Item]]) -> str:
    """The items for a reminder. The whole list is still in the conversation or file."""
    lines = []
    for number, item in items[:MAX_SHOWN]:
        text = item["text"]
        if len(text) > MAX_LENGTH:
            text = f"{text[: MAX_LENGTH - 1]}…"
        note = item.get("note")
        if note is not None and len(note) > MAX_LENGTH:
            note = f"{note[: MAX_LENGTH - 1]}…"
        shown_item: Item = {**item, "text": text}
        if note is not None:
            shown_item["note"] = note
        lines.append(describe((number, shown_item)))
    if left := len(items) - len(lines):
        lines.append(f"({left} more)")
    return "\n".join(lines)


def has_answered(message: AgentMessage) -> TypeGuard[AssistantMessage]:
    """Whether it is an answer, and no failed or interrupted one."""
    return message["role"] == "assistant" and message["stopReason"] not in (
        "error",
        "aborted",
    )


def is_question(answer: AssistantMessage) -> bool:
    """Whether its text ends in a question mark, or in one and a note such as "(y/n)"."""
    text = "".join(b["text"] for b in answer["content"] if b["type"] == "text")
    # Only the end, because the search is slow in a long text full of brackets.
    without_note = re.sub(r"[(\[][^()\[\]]*[)\]]\W*$", "", text[-500:])
    return ends_in_question_mark(text) or ends_in_question_mark(without_note)


def ends_in_question_mark(text: str) -> bool:
    """Whatever quotes or Markdown follow, or an exclamation mark."""
    for char in reversed(text):
        if char in "?？؟":  # noqa: RUF001, also the full-width and the Arabic one
            return True
        # White space and invisible characters are Z, C and M.
        kind = unicodedata.category(char)
        if char not in "\"'*_~!" and kind[0] not in "ZCM" and kind not in SKIPPED:
            return False
    return False
