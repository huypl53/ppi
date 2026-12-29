"""The names that settings can have, to warn about one that is misspelled."""

import json
from collections.abc import Mapping
from difflib import get_close_matches

type Names = Mapping[str, "Names"]

ANY = "*"
"""Stands for the names that the user chooses, which are not compared."""

_PRICES: Names = dict.fromkeys(("input", "output", "cacheRead", "cacheWrite"), {})
_COMPACTION: Names = dict.fromkeys(
    ("reserveTokens", "keepRecentTokens", "thresholdPercent"), {}
)
_MODEL: Names = {
    "id": {},
    "contextWindow": {},
    "maxTokens": {},
    "reasoning": {},
    "input": {},
    "cost": {**_PRICES, "tiers": {**_PRICES, "inputTokensAbove": {}}},
}
NAMES: Names = {
    "defaultProvider": {},
    "defaultModel": {},
    "httpIdleTimeoutMs": {},
    "auditChanges": {},
    "extensions": {},
    "providers": {ANY: {"baseUrl": {}, "apiKey": {}, "api": {}, "models": _MODEL}},
    "compaction": {**_COMPACTION, "enabled": {}, "modelOverrides": {ANY: _COMPACTION}},
    "retry": dict.fromkeys(
        ("enabled", "maxRetries", "baseDelayMs", "maxAgentDelayMs"), {}
    ),
    # Those of the built-in extensions, which are not imported while they are off.
    "backgroundAgents": {},
    "backgroundJobs": {},
    "checkCommands": {},
    "checkTimeout": {},
    "fallbackModels": {},
    "loopGuardLimit": {},
    "presets": {},
    "subagentFollowUps": {},
    "todoReminders": {},
}
"""Every name that `ppi` and its built-in extensions read, with those inside it. In a
list, they are those of each item. A test fails if one is read that is not here."""

NEAR = 0.77
"""How alike two names must be, from 0 to 1: enough for `maxRetry` and `maxRetries`.

Extensions have settings of their own, so one that is only a little alike is no mistake.
"""


def misspelled(
    settings: object, source: str, names: Names = NAMES, inside: str = ""
) -> list[str]:
    """A warning for each name that is not a setting, but nearly one."""
    if isinstance(settings, list):
        return [
            text
            for item in settings
            for text in misspelled(item, source, names, inside)
        ]
    if not isinstance(settings, Mapping):
        return []
    found = []
    for name, value in settings.items():
        if (within := names.get(name, names.get(ANY))) is not None:
            found += misspelled(value, source, within, f"{inside}{name}.")
        elif near := get_close_matches(str(name), names, 1, NEAR):
            # With the right name beside it, that one is in use.
            if near[0] not in settings:
                written, meant = (
                    json.dumps(inside + text, ensure_ascii=False)
                    for text in (str(name), near[0])
                )
                found.append(
                    f"{source}: {written} is not a setting. Did you mean {meant}?"
                )
    return found
