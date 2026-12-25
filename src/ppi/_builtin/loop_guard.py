"""Stop a model that repeats the same tool call without getting anywhere.

A repetition is the same tool with the same input and the same result, with no
successful `edit` or `write` in between. A message of the user or of an extension starts
the count again. What is blocked is recorded by `ppi.audit` with its reason, as for every
extension.
"""

import json
from dataclasses import dataclass

from ppi import (
    ExtensionAPI,
    ExtensionContext,
    MessageEnd,
    SettingsError,
    ToolCallDecision,
    ToolCallEvent,
    ToolResultEvent,
    TurnStartEvent,
)

SETTING = "loopGuardLimit"
WORK = ("edit", "write")
DEFAULT_LIMIT = 3
"""How many calls in a row of the same kind the guard lets through."""
BLOCKS = 2
"""How many answers the model is told why in before the run is stopped."""

WHY = (
    "The loop guard blocked this call: it is the {when} call in a row that repeats "
    "{what} with the same input and the same result, and no successful edit or write "
    "in between. Do not repeat it. Try something else."
)
STOPPED = (
    "Stopped by the loop guard: the model kept repeating {what} with the same input "
    "and the same result, even after being told twice. It should change its plan, "
    "not repeat itself."
)


@dataclass
class Streak:
    """The last call that ended, and what the guard did about its kind since."""

    tool: str = ""
    given: str = ""
    result: str = ""
    count: int = 0
    blocked: int = 0
    fresh: bool = True


def extension(pi: ExtensionAPI) -> None:
    streak = Streak()
    limit = pi.get_settings().get(SETTING, DEFAULT_LIMIT)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 2:
        raise SettingsError(
            f'"{SETTING}" in the settings must be a whole number of at least 2, '
            f"not {limit!r}."
        )

    @pi.on("message_end")
    def _(event: MessageEnd, _: ExtensionContext) -> None:
        nonlocal streak
        # Something new, such as the end of a background job, so the same call can bring
        # another result now. If it does not, the count has to be able to stop it again.
        if event["message"]["role"] in ("user", "custom"):
            streak = Streak()

    @pi.on("tool_call")
    def _(event: ToolCallEvent, ctx: ExtensionContext) -> ToolCallDecision | None:
        nonlocal streak
        if streak.tool != event["toolName"] or to_json(event["input"]) != streak.given:
            return None
        what = f'the tool "{event["toolName"]}"'
        first = streak.fresh
        # The first call of an answer is one more; its siblings repeat it at once.
        count = streak.count + 1 if first else streak.count
        if count < limit:
            # A call that runs is counted when its result ends the streak.
            return None
        if first:
            # A call that is blocked gets no result, so it is counted here, once per
            # answer: siblings are blocked before any has a result, and are one time
            # that the model repeats the call, not one each.
            streak.fresh = False
            streak.count = count
            streak.blocked += 1
            if streak.blocked > BLOCKS:
                ctx.abort()
                ctx.ui.notify(STOPPED.format(what=what), "warning")
        return {"block": True, "reason": WHY.format(what=what, when=which(count))}

    @pi.on("turn_start")
    def _(_: TurnStartEvent, __: ExtensionContext) -> None:
        nonlocal streak
        # Each answer is checked before any of its calls has a result.
        streak.fresh = True

    @pi.on("tool_result")
    def _(event: ToolResultEvent, _: ExtensionContext) -> None:
        nonlocal streak
        # Only a change that succeeded got the model anywhere, so only it ends a streak.
        if event["toolName"] in WORK and event["isError"]:
            return
        given, result = to_json(event["input"]), to_json(event["content"])
        same = (event["toolName"], given, result) == (
            streak.tool,
            streak.given,
            streak.result,
        )
        streak = Streak(
            event["toolName"], given, result, streak.count + 1 if same else 1
        )


def to_json(value: object) -> str:
    """The text to compare, whatever the model made of the order of the fields."""
    try:
        return json.dumps(value, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return repr(value)


def which(number: int) -> str:
    """As one says it: the third call, the fourth, and so on."""
    return {2: "second", 3: "third", 4: "fourth", 5: "fifth"}.get(number, f"{number}th")
