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
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.metadata import Distribution, EntryPoint
from importlib.metadata import version as installed_version
from itertools import islice
from pathlib import Path
from types import ModuleType
from typing import Any

from ppi import _builtin
from ppi._diff import Part
from ppi._local import Imported, file_hash, is_builtin, python_files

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
        *("session_start", "session_shutdown", "session_compact", "interrupt"),
        *("session_before_compact", "agent_start", "agent_end", "agent_settled"),
        *("turn_start", "turn_end", "tool_execution_start", "tool_call"),
    }
)
"""The other events show an extension what one may still replace or take away."""


def actor() -> Actor:
    """Who acts now. Empty if it is no extension, or if nobody can tell."""
    return _actor.get() or {}


def acting_for(extension: str) -> Actor:
    """What this extension is doing, as far as that is known."""
    who = actor()
    return who if who.get("extension") == extension else {"extension": extension}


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


class KnownChanges:
    """Where a branch already holds a change, so that no text is saved twice.

    It only keeps hashes, because the texts can be long.
    """

    def __init__(self) -> None:
        self._places: dict[bytes, dict[str, object]] = {}
        self._length = 0
        """How much of the branch has been read."""

    def refer(
        self,
        branch: Sequence[Mapping[str, object]],
        kind: str,
        extension: str,
        parts: list[Part],
    ) -> list[Part]:
        """The parts, each with `sameAs` if an entry like the next one has it already.

        The entries themselves are read, because one that could not be saved is not there.
        """
        for entry in islice(branch, self._length, None):
            data = entry.get("data")
            if not (is_audit(entry) and isinstance(data, Mapping)):
                continue
            change = data.get("change")
            for number, part in enumerate(change if isinstance(change, list) else ()):
                if isinstance(part, Mapping) and "sameAs" not in part:
                    name = _hash_of(data.get("kind"), data.get("extension"), part)
                    place = {"entryId": entry["id"], "part": number}
                    self._places.setdefault(name, place)
        self._length = len(branch)
        return [
            {"path": part["path"], "sameAs": place}
            if (place := self._places.get(_hash_of(kind, extension, part)))
            else part
            for part in parts
        ]


def _hash_of(kind: object, extension: object, part: Mapping[str, object]) -> bytes:
    # Without the path, because a message moves as the conversation grows.
    texts = {name: value for name, value in part.items() if name != "path"}
    text = json.dumps([kind, extension, texts], sort_keys=True)
    return hashlib.sha256(text.encode()).digest()


def code_of(source: Callable[..., object]) -> Any:
    """The function, or the type of another object.

    An object itself, and what is bound to a function, can hold an API key.
    """
    while isinstance(source, functools.partial):
        source = source.func
    return source if hasattr(source, "__qualname__") else type(source)


def describe_extension(
    name: str, source: Imported | EntryPoint | Callable[..., object]
) -> dict[str, object]:
    """Which code an extension consists of. Call it right after that was loaded."""
    version = None
    if isinstance(source, EntryPoint):
        version = package_identity(source.dist)[1] if source.dist else None
        outermost = 1
        if is_builtin(source):
            # Its own code, and not all of ppi.
            version = installed_version("ppi-agent")
            outermost = _builtin.__name__.count(".") + 2
        root, hashes = _package(source.module, outermost)
    elif isinstance(source, Imported):
        root, main = source.file.path, source.code.path
        # What really ran, which can be older than the files.
        hashes = {root: source.code.hashes[main]}
        if root.name == "__init__.py":
            # Where it finds its helpers, also if it is a link.
            root, hashes = main.parent, source.code.hashes
    else:
        root = _file(source)
        hashes = {root: file_hash(root)} if root else {}
    return {
        "name": name,
        "source": str(root) if root else None,
        "version": version,
        "sha256": _digest(root, hashes) if root else None,
    }


def _file(source: Callable[..., object]) -> Path | None:
    try:
        found = inspect.getsourcefile(inspect.unwrap(code_of(source)))
    except (TypeError, ValueError):
        # It was written in C.
        return None
    return Path(found).absolute() if found else None


def _package(module: str, outermost: int) -> tuple[Path | None, dict[Path, str | None]]:
    """The outermost package with the module, and the hashes of its Python files.

    `outermost` is how many parts its name has at least. A namespace has no file, and holds other packages as well.
    """
    parts = module.split(".")
    for end in range(outermost, len(parts) + 1):
        found = sys.modules.get(".".join(parts[:end]))
        if found and getattr(found, "__file__", None):
            return _hashed(found)
    return None, {}


@functools.cache
def _hashed(module: ModuleType) -> tuple[Path, dict[Path, str | None]]:
    """Read only once: a reload and a child session run the code of the first import."""
    path = Path(module.__file__ or "").absolute()
    if hasattr(module, "__path__"):
        files = python_files(path.parent)
        return path.parent, {file: file_hash(file) for file in files}
    return path, {path: file_hash(path)}


@functools.cache
def package_identity(package: Distribution) -> tuple[str, str]:
    """Its name and version when it was first used. It can be replaced meanwhile."""
    return package.name, package.version


def _digest(root: Path, hashes: Mapping[Path, str | None]) -> str | None:
    """That of the file, or of a list of them as `sha256sum` prints it."""
    if list(hashes) == [root]:
        return hashes[root]
    if None in hashes.values():
        # One cannot be read.
        return None
    lines = [
        f"{value}  {name}\n"
        for name, value in sorted(
            (Path(os.path.relpath(file, root)).as_posix(), value)
            for file, value in list(hashes.items())
        )
    ]
    return hashlib.sha256(os.fsencode("".join(lines))).hexdigest()
