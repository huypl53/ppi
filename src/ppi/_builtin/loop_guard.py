"""Stop a model that repeats the same tool call without getting anywhere.

A repetition is the same tool with the same input and the same result, with no
successful `edit` or `write` in between. The count is kept in the session, so a
continued one goes on where it stopped, and a prompt of the user starts it again.
"""

import json
from dataclasses import dataclass
from typing import Any

from ppi import (
    BeforeAgentStartEvent,
    ExtensionAPI,
    ExtensionContext,
    InputEvent,
    SessionStartEvent,
    SettingsError,
    ToolCallDecision,
    ToolCallEvent,
    ToolResultEvent,
)

NAME = "loop-guard"
SETTING = "loopGuardLimit"
WORK = ("edit", "write")
"""A call of one of these that runs ends a streak: the model is getting somewhere."""
DEFAULT_LIMIT = 3
"""How many calls in a row of the same kind the guard lets through."""
MAX_BLOCKS = 2
"""How often it blocks a call before it stops the run, for each prompt of the user."""

WHY = (
    "The loop guard blocked this call: it is the {when} call in a row that repeats "
    "{what} with the same input and the same result, and no successful edit or write "
    "in between. Do not repeat it. Try something else."
)
STOPPED = (
    "Stopped by the loop guard: the model kept repeating {what} with the same input "
    "and the same result. It should change its plan, not repeat itself."
)


@dataclass
class Streak:
    """The last call that ended, and how many of it have ended the same way."""

    tool: str = ""
    given: str = ""
    result: str = ""
    count: int = 0

    def again(self, tool: str, given: str, result: str) -> bool:
        """Whether a call that has ended is one more of this streak, and count it."""
        same = (tool, given, result) == (self.tool, self.given, self.result)
        self.tool, self.given, self.result = tool, given, result
        self.count = self.count + 1 if same else 1
        return same


@dataclass
class Prompt:
    """What the guard has done since the last prompt of the user."""

    blocked: int = 0
    is_waiting: bool = False
    """Whether it has stopped a run that has not ended yet."""


def extension(pi: ExtensionAPI) -> None:
    streak = Streak()
    prompts = [Prompt()]
    limit = pi.get_settings().get(SETTING, DEFAULT_LIMIT)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 2:
        raise SettingsError(
            f'"{SETTING}" in the settings must be a whole number of at least 2, '
            f"not {limit!r}."
        )

    @pi.on("session_start")
    def _(event: SessionStartEvent, ctx: ExtensionContext) -> None:
        """Read the count from the session, so that a continued one goes on."""
        nonlocal streak, prompts
        streak = Streak()
        prompts = [Prompt()]
        for entry in ctx.session.get_branch():
            match entry:
                case {
                    "customType": "loop-guard",
                    "data": {"tool": str(tool), "blocked": count},
                }:
                    # How long the streak was when the file saw it last. The results
                    # are not kept: what the model gets may differ now.
                    streak = Streak(tool, "", "", int(count))
                case {"customType": "loop-guard", "data": {"stopped": True}}:
                    prompts = [Prompt(is_waiting=True)]

    @pi.on("input")
    def _(event: InputEvent, _: ExtensionContext) -> None:
        # What the session takes as a prompt of the user starts the count again.
        prompts.append(Prompt())

    @pi.on("before_agent_start")
    def _(event: BeforeAgentStartEvent, _: ExtensionContext) -> None:
        # A run that the guard stopped may not go on by itself. A message of an
        # extension belongs to the same prompt, and does not lift the stop.
        if event["messageType"] == "user" and prompts[-1].is_waiting:
            prompts.append(Prompt())

    @pi.on("tool_call")
    def _(event: ToolCallEvent, ctx: ExtensionContext) -> ToolCallDecision | None:
        if prompts[-1].is_waiting:
            # The run was stopped, and what comes now is not a new prompt: a message
            # of an extension, or the rest of a turn. Nothing may run until the user
            # speaks, and `before_agent_start` lifts the stop when they do.
            return {"block": True, "reason": STOPPED.format(what="the last call")}
        if streak.tool in WORK:
            # The change got through, so the model is getting somewhere.
            streak.tool = ""
        if streak.tool != event["toolName"] or to_json(event["input"]) != streak.given:
            return None
        count = streak.count + 1
        if count < limit:
            return None
        what = f'the tool "{event["toolName"]}"'
        reason = WHY.format(what=what, when=which(count))
        pi.append_entry(
            NAME, {"blocked": count, "tool": event["toolName"], "input": event["input"]}
        )
        prompts[-1].blocked += 1
        # The model reads the reason as the result of the call, so it can change its
        # plan. Twice was enough: it repeats itself whatever it is told.
        if prompts[-1].blocked < MAX_BLOCKS:
            return {"block": True, "reason": reason}
        # This also saves the reason and the call, and the prompt then ends as
        # aborted, which the session records.
        ctx.abort()
        return {"block": True, "reason": STOPPED.format(what=what)}

    @pi.on("tool_result")
    def _(event: ToolResultEvent, _: ExtensionContext) -> None:
        # A result of an edit or write that ran already made `tool_call` forget the
        # streak, so this begins a new one. The count of one that was blocked comes
        # from the file, and the result that the model got: without it, a repetition
        # of the blocked call would be a streak of one, not of one more.
        streak.again(
            event["toolName"], to_json(event["input"]), to_json(event["content"])
        )

    @pi.on("agent_end")
    def _(event: Any, _: ExtensionContext) -> None:
        if prompts[-1].blocked >= MAX_BLOCKS:
            pi.append_entry(NAME, {"stopped": True})


def to_json(value: object) -> str:
    """The text to compare, whatever the model made of the order of the fields."""
    try:
        return json.dumps(value, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return repr(value)


def which(number: int) -> str:
    """As one says it: the third call, the fourth, and so on."""
    return {2: "second", 3: "third", 4: "fourth", 5: "fifth"}.get(number, f"{number}th")
