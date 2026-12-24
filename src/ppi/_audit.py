"""What the session records about extensions and the user's answers, for an auditor.

`AgentSession._note` saves the entries. This knows who is acting, what must not be
recorded, and which code an extension consists of.
"""

import functools
import hashlib
import inspect
import json
import os
import sys
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.metadata import EntryPoint
from importlib.metadata import version as installed_version
from pathlib import Path
from typing import Any

from ppi import _builtin

TYPE = "ppi.audit"
"""The `customType` of the entries."""

type Actor = Mapping[str, str]
"""The extension whose code runs, and why it does, as fields of an entry."""

# A variable of the context, because tasks that the extension starts inherit it.
_actor: ContextVar[Actor | None] = ContextVar("ppi_actor", default=None)

PARENT: Actor = {"by": "parent"}
"""What a child session records of its parent, whose tool calls are not in its file."""

outcomes: ContextVar[list[str] | None] = ContextVar("ppi_outcomes", default=None)
"""Set while a session shows a dialog, for the session that it may pass the dialog on to.

The other one does not record the dialog again, but adds how it ended here.
"""

_SAW_ONLY_WHAT_IS_SAVED = frozenset(
    {
        *("session_start", "session_shutdown", "session_compact"),
        *("session_before_compact", "agent_start", "agent_end", "agent_settled"),
        *("turn_start", "turn_end", "tool_execution_start", "tool_call"),
    }
)
"""The other events show an extension what one may still replace or take away."""


def actor() -> Actor:
    """Who acts now. Empty if it is no extension, or if nobody can tell."""
    return _actor.get() or {}


@contextmanager
def acting(who: Actor) -> Generator[None]:
    token = _actor.set(who)
    try:
        yield
    finally:
        _actor.reset(token)


def handling(extension: str, event: Mapping[str, object]) -> Actor:
    """The handler of an event, with the tool call that the event is about.

    Never pass an event that an extension could change.
    """
    message = event.get("message")
    is_result = isinstance(message, Mapping) and message.get("role") == "toolResult"
    about = {**message, **event} if is_result else event
    return {
        "extension": extension,
        "event": str(event["type"]),
        **{
            name: str(about[name])
            for name in ("toolCallId", "toolName")
            if name in about
        },
    }


def may_quote(*, can_redact_results: bool) -> bool:
    """Whether the text of a dialog can be recorded.

    An extension that redacts something can ask about it, and quote it. A tool can return
    the answer, and an extension take it out of the result.
    """
    who = actor()
    if "event" in who:
        return who["event"] in _SAW_ONLY_WHAT_IS_SAVED
    return not (can_redact_results and "toolCallId" in who)


def is_same(one: object, other: object) -> bool:
    """As JSON, because in Python True equals 1."""
    return json.dumps(one, sort_keys=True) == json.dumps(other, sort_keys=True)


def is_audit(entry: Mapping[str, object]) -> bool:
    return entry.get("type") == "custom" and entry.get("customType") == TYPE


def code_of(source: Callable[..., object]) -> Any:
    """The function, or the type of another object.

    An object itself, and what is bound to a function, can hold an API key.
    """
    while isinstance(source, functools.partial):
        source = source.func
    return source if hasattr(source, "__qualname__") else type(source)


def describe_extension(
    name: str, source: str | os.PathLike[str] | EntryPoint | Callable[..., object]
) -> dict[str, object]:
    """Which code an extension consists of. Call it right after that was loaded."""
    version = None
    if isinstance(source, EntryPoint):
        version = source.dist.version if source.dist else None
        outermost = 1
        if source.module.startswith(f"{_builtin.__name__}."):
            # Its own code, and not all of ppi.
            version = installed_version("ppi-agent")
            outermost = _builtin.__name__.count(".") + 2
        root, files = _package(source.module, outermost)
    else:
        root = _file(source)
        files = [root] if root else []
        if (
            root
            and root.name == "__init__.py"
            and isinstance(source, str | os.PathLike)
        ):
            # Where it finds its helpers, also if it is a link.
            root = Path(os.path.realpath(root)).parent
            files = _python_files(root)
    return {
        "name": name,
        "source": str(root) if root else None,
        "version": version,
        "sha256": _digest(root, files) if root else None,
    }


def _file(source: str | os.PathLike[str] | Callable[..., object]) -> Path | None:
    if isinstance(source, str | os.PathLike):
        return Path(source).expanduser().absolute()
    try:
        found = inspect.getsourcefile(inspect.unwrap(code_of(source)))
    except (TypeError, ValueError):
        # It was written in C.
        return None
    return Path(found).absolute() if found else None


def _package(module: str, outermost: int) -> tuple[Path | None, list[Path]]:
    """The outermost package with the module, and its Python files.

    `outermost` is how many parts its name has at least. A namespace has no file, and holds other packages as well.
    """
    parts = module.split(".")
    for end in range(outermost, len(parts) + 1):
        found = sys.modules.get(".".join(parts[:end]))
        if file := getattr(found, "__file__", None):
            path = Path(file).absolute()
            if hasattr(found, "__path__"):
                return path.parent, _python_files(path.parent)
            return path, [path]
    return None, []


def _python_files(folder: Path) -> list[Path]:
    # A folder can have such a name, and a link lead nowhere.
    return [file for file in folder.rglob("*.py") if file.is_file()]


def _digest(root: Path, files: list[Path]) -> str | None:
    """That of the file, or of a list of them as `sha256sum` prints it."""
    try:
        if files == [root]:
            return hashlib.sha256(root.read_bytes()).hexdigest()
        lines = [
            f"{hashlib.sha256(file.read_bytes()).hexdigest()}  {name}\n"
            for name, file in sorted(
                (file.relative_to(root).as_posix(), file) for file in files
            )
        ]
    except OSError:
        return None
    return hashlib.sha256(os.fsencode("".join(lines))).hexdigest()
