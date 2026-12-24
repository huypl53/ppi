"""What a session finds on disk, and what of a project the user has approved."""

import fcntl
import json
import os
import tempfile
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import EntryPoint
from pathlib import Path
from typing import TYPE_CHECKING

from ppi._contract import call
from ppi._local import (
    BUILTIN,
    builtin_extension,
    enabled_extensions,
    find_extensions,
)
from ppi._models import Models, load_settings, project_settings
from ppi._types import PpiError, SettingsError

if TYPE_CHECKING:
    from ppi._extensions import Extension

type Source = Extension | str | os.PathLike[str] | EntryPoint


@dataclass(frozen=True)
class ProjectInfo:
    """A project that has something to load, which needs the approval of the user."""

    path: str
    """Its directory, without symbolic links."""
    resources: tuple[Path, ...]
    """The settings file and the files of extensions. Each can be a symbolic link.

    If the directory of the extensions cannot be read, it is here instead of them.

    An extension can import further files. Nothing has been read yet, only listed.
    """


type TrustChooser = Callable[[ProjectInfo], Awaitable[bool | None] | bool | None]


class Resources:
    """What a session loads when it starts, and again at each reload."""

    def __init__(
        self,
        cwd: str,
        settings: Mapping[str, object] | None,
        extensions: Sequence[Source],
        packages: Sequence[EntryPoint],
        discover: bool,
        trust: bool | TrustChooser,
    ) -> None:
        self._cwd = cwd
        self._settings = settings
        self._given: list[Source] = []
        self._builtin: list[EntryPoint] = []
        for item in extensions:
            if isinstance(item, str) and item.startswith(BUILTIN):
                self._builtin.append(builtin_extension(item))
            else:
                self._given.append(item)
        self._packages = list(packages)
        self._discover = discover
        self._trust = trust
        self.is_trusted = trust is True
        """Whether the user has approved the project, as of the last start or reload."""
        self._found: tuple[Mapping[str, object], list[Source]] = {}, []
        """The settings and the extensions of then, without the built-in ones."""

    async def find(self) -> tuple[Models, list[Source]]:
        """The providers of the settings, and the extensions in the order to load them.

        Until the project is trusted, its files are only listed.
        """
        found = list(self._given)
        settings = self._settings
        is_trusted = self.is_trusted
        if self._discover:
            if settings is None:
                # First, because if they are damaged the question would be in vain.
                settings = load_settings()
            project, problem = _look_into(
                self._cwd, with_settings=self._settings is None
            )
            if callable(self._trust):
                # Each time, because the decision can have changed.
                is_trusted = (
                    bool(project.resources) and await call(self._trust, project) is True
                )
            if is_trusted and problem:
                raise problem
            resources = list(project.resources) if is_trusted else []
            if (
                self._settings is None
                and resources
                and resources[0].name == "settings.json"
            ):
                settings = project_settings(settings, resources.pop(0))
            found += self._local(resources)
        found += self._packages
        settings = settings or {}
        models = Models(settings)
        builtin = dict.fromkeys([*self._builtin, *enabled_extensions(settings)])
        self.is_trusted = is_trusted
        self._found = settings, found
        # Last, so that any other extension can replace their tools.
        return models, [*found, *builtin]

    def for_child(self) -> "Resources":
        """The same for a child session, and not what is on disk by now.

        If the file of a permission gate is gone, loading it must fail. The built-in
        extensions are left out, because a sub-agent gets no others and no todo list.
        """
        settings, found = self._found
        settings = {key: settings[key] for key in settings if key != "extensions"}
        return Resources(self._cwd, settings, found, (), False, self.is_trusted)

    def _local(self, project: list[Path]) -> Iterator[Path]:
        """As in pi, a file loads once, also if links or `-e` lead to it again."""
        seen = {
            _identity(_file(item))
            for item in self._given
            if isinstance(item, str | os.PathLike)
        }
        for path in (*project, *find_extensions(_global_folder() / "extensions")):
            if (identity := _identity(path)) not in seen:
                seen.add(identity)
                yield path


def _global_folder() -> Path:
    return Path.home() / ".ppi"


def _is_same(one: str | Path, other: str | Path) -> bool:
    """By identity: macOS finds a directory in any case and Unicode form."""
    try:
        return os.path.samefile(one, other)
    except (OSError, ValueError):
        return str(one) == str(other)


def _identity(path: Path) -> object:
    """Equal for two paths of one file.

    Its directory counts too: equal files can be hard links, with other helpers each.
    """
    place = os.path.realpath(path)
    try:
        file, folder = os.stat(place), os.stat(os.path.dirname(place))
    except OSError:
        return place
    return file.st_dev, file.st_ino, folder.st_dev, folder.st_ino


def _look_into(cwd: str, *, with_settings: bool) -> tuple[ProjectInfo, PpiError | None]:
    """The project, and why its extensions cannot be listed, if so.

    That must not stop us before the project is trusted. As in pi, only the directory
    itself counts, and not those above it.
    """
    path = os.path.realpath(cwd)
    folder = Path(path, ".ppi")
    if _is_same(folder, _global_folder()):
        # In the home directory it is the user's own.
        return ProjectInfo(path, ()), None
    settings = folder / "settings.json"
    has_settings = with_settings and os.path.lexists(settings)
    problem = None
    try:
        extensions = find_extensions(folder / "extensions")
    except PpiError as error:
        extensions, problem = [folder / "extensions"], error
    # New kinds of resources that need trust belong here.
    resources = (*([settings] if has_settings else []), *extensions)
    return ProjectInfo(path, resources), problem


def _file(given: str | os.PathLike[str]) -> Path:
    path = Path(given).expanduser()
    return path / "__init__.py" if path.is_dir() else path


def load_project_trust(path: str | os.PathLike[str]) -> bool | None:
    """What the user decided about a project, or None without a decision.

    Decisions are in `~/.ppi/trust.json`, by the path of the directory without symbolic
    links. As in pi, one also counts for the directories inside of it, and the closest one
    wins. If there are two for one directory, a no wins. Raises a SettingsError if the file cannot be used, which is not a yes.
    """
    decisions = _read_decisions()
    place = Path(os.path.realpath(path))
    for folder in (place, *place.parents):
        if found := [
            decision
            for key, decision in decisions.items()
            if decision is not None
            and _is_same(key, folder)
            and not (decision and _has_link(key))
        ]:
            return all(found)
    return None


def _has_link(path: str) -> bool:
    """Whether it leads to another directory now than to the one that got the yes."""
    return os.path.realpath(path) != os.path.normpath(path)


def save_project_trust(path: str | os.PathLike[str], trusted: bool) -> None:
    """Remember what the user decided. Raises a SettingsError if that is not possible."""
    if not isinstance(trusted, bool):
        raise TypeError(f"The decision must be True or False, not {trusted!r}")
    file = _trust_file()
    try:
        file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with open(file.with_suffix(".lock"), "wb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            place = os.path.realpath(path)
            decisions = {
                key: decision
                for key, decision in _read_decisions().items()
                if not _is_same(key, place)
            }
            decisions[place] = trusted
            text = json.dumps(decisions, indent=2, sort_keys=True) + "\n"
            # Through a link, because the file may be kept somewhere else.
            target = file.resolve()
            # Only the owner can read or change this one.
            descriptor, draft = tempfile.mkstemp(prefix=".trust-", dir=target.parent)
            try:
                with open(descriptor, "w", encoding="utf-8") as stream:
                    stream.write(text)
                os.replace(draft, target)
            except BaseException:
                os.unlink(draft)
                raise
    except OSError as error:
        raise SettingsError(
            f"Could not save the decision about the project in {file}: {error.strerror}."
        ) from error


def _trust_file() -> Path:
    return _global_folder() / "trust.json"


def _read_decisions() -> dict[str, bool | None]:
    file = _trust_file()
    try:
        decisions = json.loads(file.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, NotADirectoryError):
        return {}
    except (OSError, ValueError, RecursionError) as error:
        raise SettingsError(
            f"Could not use {file}: {error}. Repair or delete it."
        ) from error
    if not isinstance(decisions, dict) or any(
        value is not None and not isinstance(value, bool)
        for value in decisions.values()
    ):
        raise SettingsError(
            f"Could not use {file}: it must be a JSON object that has true or false for "
            "each directory. Repair or delete it."
        )
    return decisions
