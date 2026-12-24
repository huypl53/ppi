"""What a session finds on disk, and what of a project the user has approved."""

import fcntl
import json
import os
import tempfile
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import EntryPoint
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ppi._contract import call
from ppi._local import find_extensions
from ppi._models import Models, load_settings, project_settings
from ppi._types import SettingsError

if TYPE_CHECKING:
    from ppi._extensions import Extension

type Origin = Literal["given", "project", "global", "package"]
"""Why an extension is loaded, in the order in which they load."""
type Source = Extension | str | os.PathLike[str] | EntryPoint


@dataclass(frozen=True)
class ProjectInfo:
    """A project that has something to load, which needs the approval of the user."""

    path: str
    """Its directory, without symbolic links."""
    resources: tuple[Path, ...]
    """The settings file and the files of extensions. Each can be a symbolic link.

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
        self._given = list(extensions)
        self._packages = list(packages)
        self._discover = discover
        self._trust = trust
        self.is_trusted = trust is True
        """Whether the user has approved the project. It stays so until the end."""

    async def find(self) -> tuple[Models, list[tuple[Source, Origin]]]:
        """The providers of the settings, and the extensions in the order to load them.

        Until the project is trusted, its files are only listed.
        """
        found: list[tuple[Source, Origin]] = [(item, "given") for item in self._given]
        settings = self._settings
        if self._discover:
            project = _look_into(self._cwd, with_settings=settings is None)
            if project.resources and not self.is_trusted and callable(self._trust):
                self.is_trusted = await call(self._trust, project) is True
            resources = list(project.resources) if self.is_trusted else []
            if settings is None:
                settings = load_settings()
                if resources and resources[0].name == "settings.json":
                    settings = project_settings(settings, resources.pop(0))
            found += self._local(resources)
        found += [(item, "package") for item in self._packages]
        return Models(settings or {}), found

    def _local(self, project: list[Path]) -> Iterator[tuple[Source, Origin]]:
        """As in pi, a file loads once, also if links or `-e` lead to it again."""
        seen = {
            os.path.realpath(_file(item))
            for item in self._given
            if isinstance(item, str | os.PathLike)
        }
        user = find_extensions(_global_folder() / "extensions")
        extensions: list[tuple[Path, Origin]] = [
            *((path, "project") for path in project),
            *((path, "global") for path in user),
        ]
        for path, origin in extensions:
            if (place := os.path.realpath(path)) not in seen:
                seen.add(place)
                yield path, origin


def _global_folder() -> Path:
    return Path.home() / ".ppi"


def _look_into(cwd: str, *, with_settings: bool) -> ProjectInfo:
    """As in pi, only the directory itself counts, and not those above it."""
    path = os.path.realpath(cwd)
    folder = Path(path, ".ppi")
    if os.path.realpath(folder) == os.path.realpath(_global_folder()):
        # In the home directory it is the user's own.
        return ProjectInfo(path, ())
    settings = folder / "settings.json"
    # New kinds of resources that need trust belong here.
    return ProjectInfo(
        path,
        (
            *([settings] if with_settings and os.path.lexists(settings) else []),
            *find_extensions(folder / "extensions"),
        ),
    )


def _file(given: str | os.PathLike[str]) -> Path:
    path = Path(given).expanduser()
    return path / "__init__.py" if path.is_dir() else path


def load_project_trust(path: str | os.PathLike[str]) -> bool | None:
    """What the user decided about a project, or None without a decision.

    Decisions are in `~/.ppi/trust.json`, by the path of the directory without symbolic
    links. As in pi, one also counts for the directories inside of it, and the closest one
    wins. Raises a SettingsError if the file cannot be used, which is not a yes.
    """
    decisions = _read_decisions()
    place = Path(os.path.realpath(path))
    for folder in (place, *place.parents):
        if (decision := decisions.get(str(folder))) is not None:
            return decision
    return None


def save_project_trust(path: str | os.PathLike[str], trusted: bool) -> None:
    """Remember what the user decided. Raises a SettingsError if that is not possible."""
    if not isinstance(trusted, bool):
        raise TypeError(f"The decision must be True or False, not {trusted!r}")
    file = _trust_file()
    try:
        file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with open(file.with_suffix(".lock"), "wb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            decisions = _read_decisions()
            decisions[os.path.realpath(path)] = trusted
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
