"""What to say about a text that looks like a command and is none.

The conversation in the terminal asks this before it sends a text. An extension that is
off is not imported, so its commands are kept here, and a test fails when this list
differs from what the extensions register.
"""

import re
from collections.abc import Iterable, Mapping
from difflib import get_close_matches

OFF: Mapping[str, str] = {
    "agents": "subagent",
    "jobs": "background",
    "preset": "presets",
    "todos": "todo",
    "trace": "trace",
}
"""The commands of the built-in extensions, each with the name of its extension. Those
of `loop_guard`, `fallback` and `check` add no command."""

NEAR = 0.6
"""How alike two names must be, from 0 to 1. `modle` and `model` are, `zzzz` is not."""

LOOKS = re.compile(r"/[a-zA-Z][a-zA-Z0-9_:-]*")
"""A command as it looks: a slash, a letter, and then letters, digits, `-`, `_` or `:`.

So `/tmp/x.py` is not one, and `/` alone is not either.
"""


def unknown(
    text: str, commands: Iterable[str], enabled: Iterable[str] = ()
) -> str | None:
    """Why the first word of `text` is no command, or None if it may be sent.

    `commands` are all that can be run now, as `/name`. `enabled` are the built-in
    extensions that are on, as `builtin:name`. What comes back says how to send the text
    anyway.
    """
    first = text.partition(" ")[0]
    if not LOOKS.fullmatch(first):
        return None
    name = first[1:]
    if first in commands:
        return None
    on = {entry.removeprefix("builtin:") for entry in enabled}
    if owner := OFF.get(name.partition(":")[0]):
        if owner in on:
            # It is on, so another extension has a command of that name.
            return None
        return (
            f'/{name} belongs to builtin:{owner}, which is off. Add "builtin:{owner}" '
            'to "extensions" in ~/.ppi/settings.json, then /reload. To send it anyway, '
            "start with a space."
        )
    # A skill or a template can be chosen by its whole name, with a number.
    known = {command[1:].partition(":")[0] for command in commands} | set(OFF)
    near = get_close_matches(name.partition(":")[0], sorted(known), 1, NEAR)
    meant = f"Did you mean /{near[0]}? " if near else ""
    return (
        f"There is no command /{name}. {meant}/help lists the commands. To send it "
        "anyway, start with a space."
    )
