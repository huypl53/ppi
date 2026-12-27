"""What a session finds on disk, and what of a project the user has approved."""

import fcntl
import json
import os
import tempfile
from collections.abc import (
    Awaitable,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from importlib.metadata import EntryPoint, PackageNotFoundError, distribution
from pathlib import Path
from typing import TYPE_CHECKING

from ppi._contract import call
from ppi._guidance import (
    Guidance,
    Resource,
    ResourceKind,
    find_shared_skills,
    find_skills,
    find_templates,
    is_same,
)
from ppi._local import (
    BUILTIN,
    ExtensionFile,
    builtin_extension,
    enabled_extensions,
    find_extensions,
)
from ppi._models import Models, project_settings, user_settings
from ppi._names import misspelled
from ppi._types import PpiError, SettingsError
from ppi_launcher import normal_name
from ppi_launcher._contents import (
    EXTENSIONS,
    PROMPTS,
    SKILLS,
    contents,
    declared,
    folder_of,
    wrong_value,
)

if TYPE_CHECKING:
    from ppi._extensions import Extension

type Source = Extension | EntryPoint | ExtensionFile


@dataclass(frozen=True)
class ProjectInfo:
    """A project that has something to load, which needs the approval of the user."""

    path: str
    """Its directory, without symbolic links."""
    resources: tuple[Resource, ...]
    """The settings file, and the files of extensions, skills, prompt templates and agents.

    Also instruction files that are links to a place outside of their repository, because
    the others need no approval. Every file can be a symbolic link. If the directory of the
    extensions cannot be read, it is here instead of them.

    An extension can import further files, and a skill can name some for the model to read
    or run. Nothing has been read yet, only listed.
    """


type TrustChooser = Callable[[ProjectInfo], Awaitable[bool | None] | bool | None]


class Resources:
    """What a session loads when it starts, and again at each reload."""

    def __init__(
        self,
        cwd: str,
        settings: Mapping[str, object] | None,
        extensions: Sequence[Source | str | os.PathLike[str]],
        packages: Sequence[str],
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
            elif isinstance(item, str | os.PathLike):
                path = Path(item).expanduser().absolute()
                self._given.append(ExtensionFile(os.fspath(item), path))
            else:
                self._given.append(item)
        self._packages = [
            entry
            for name in {normal_name(name): name for name in packages}.values()
            for entry in _contents(name)
        ]
        self._discover = discover
        self._trust = trust
        self.is_trusted = trust is True
        """Whether the user has approved the project, as of the last start or reload."""
        self._found: Mapping[str, object] = {}
        """The settings of then."""
        self.misspelled: list[str] = []
        """A warning for each setting of then whose name is nearly right."""
        self.guidance = Guidance()
        """Without `discover` it stays as it is, for a session that got it from another."""

    async def find(self) -> tuple[Models, list[Source]]:
        """The providers of the settings, and the extensions in the order to load them.

        Until the project is trusted, its files are only listed.
        """
        found = list(self._given)
        settings = self._settings
        is_trusted = self.is_trusted
        guidance = self.guidance
        wrong = misspelled(settings, "The settings")
        if self._discover:
            if settings is None:
                # First, because if they are damaged the question would be in vain.
                settings = user_settings(wrong)
            guidance = Guidance()
            project, problem = _look_into(
                self._cwd, guidance, with_settings=self._settings is None
            )
            if callable(self._trust):
                # Each time, because the decision can have changed.
                is_trusted = (
                    bool(project.resources) and await call(self._trust, project) is True
                )
            if is_trusted and problem:
                raise problem
            resources = project.resources if is_trusted else ()
            # None if the settings were given.
            for path in _of_kind(resources, "settings"):
                settings = project_settings(settings, path, wrong)
            found += self._local(_of_kind(resources, "extension"))
            self._load(guidance, project.path, resources)
        elif self._packages:
            guidance = Guidance()
            guidance.load_skills(self._of_packages(SKILLS, guidance.warnings))
            guidance.load_templates(self._of_packages(PROMPTS, guidance.warnings))
        found += [entry for entry in self._packages if entry.group == EXTENSIONS]
        settings = settings or {}
        models = Models(settings)
        builtin = dict.fromkeys([*self._builtin, *enabled_extensions(settings)])
        # The last step, because after a failure the session goes on as it was.
        self.is_trusted = is_trusted
        self._found = settings
        self.misspelled = wrong
        self.guidance = guidance
        # Last, so that any other extension can replace their tools.
        return models, [*found, *builtin]

    def _of_packages(self, group: str, warnings: list[str]) -> list[Path]:
        find = find_skills if group == SKILLS else find_templates
        found: list[Path] = []
        for entry in self._packages:
            if entry.group == group:
                if folder := folder_of(entry):
                    found += find(folder, warnings)
                else:
                    name = entry.dist.name if entry.dist else entry.name
                    warnings.append(
                        f'The package {name} has no directory "{entry.value}" any more, '
                        "so what it holds was left out. Install the package again."
                    )
        return found

    def _load(
        self, guidance: Guidance, project: str, approved: tuple[Resource, ...]
    ) -> None:
        """As in pi, what is closer to the project counts more."""
        user = _global_folder()
        warnings = guidance.warnings
        shared = Path.home() / ".agents" / "skills"
        guidance.load_skills(
            [
                *_of_kind(approved, "skill"),
                *find_skills(user / "skills", warnings),
                *find_skills(shared, warnings, is_shared=True),
                *self._of_packages(SKILLS, warnings),
            ]
        )
        guidance.load_templates(
            [
                *_of_kind(approved, "prompt"),
                *find_templates(user / "prompts", warnings),
                *self._of_packages(PROMPTS, warnings),
            ]
        )
        if _of_kind(approved, "instructions"):
            guidance.load_instructions(user, Path(project), is_approved=True)

    def for_child(self, extensions: Sequence[Source]) -> "Resources":
        """The same for a child session, with these extensions, and none by the settings."""
        found = self._found
        settings = {key: found[key] for key in found if key != "extensions"}
        child = Resources(self._cwd, settings, extensions, (), False, self.is_trusted)
        child.guidance = self.guidance
        return child

    def _local(self, project: list[Path]) -> Iterator[ExtensionFile]:
        """As in pi, a file loads once, also if links or `-e` lead to it again."""
        seen = {
            _identity(_file(item.path))
            for item in self._given
            if isinstance(item, ExtensionFile)
        }
        for path in (*project, *find_extensions(_global_folder() / "extensions")):
            if (identity := _identity(path)) not in seen:
                seen.add(identity)
                yield ExtensionFile(str(path), path)


def _contents(package: str) -> list[EntryPoint]:
    try:
        installed = distribution(package)
    except (PackageNotFoundError, ValueError) as error:
        raise PpiError(
            f"There is no package {package!r} in the environment of this program. Install "
            "it there, or use one that `find_packages` names."
        ) from error
    found = declared(installed)
    if not found:
        raise PpiError(
            f"The package {package!r} provides nothing for ppi: it has no entry points for "
            "extensions, skills or prompt templates."
        )
    if problem := next(filter(None, map(wrong_value, found)), None):
        raise PpiError(f"The package {package!r} cannot be used. {problem}")
    return contents(installed)


def _of_kind(resources: tuple[Resource, ...], kind: str) -> list[Path]:
    return [resource.path for resource in resources if resource.kind == kind]


def _global_folder() -> Path:
    return Path.home() / ".ppi"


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


def _look_into(
    cwd: str, guidance: Guidance, *, with_settings: bool
) -> tuple[ProjectInfo, PpiError | None]:
    """The project, and why its extensions cannot be listed, if so.

    `guidance` gets the instructions that need no approval.

    That must not stop us before the project is trusted. As in pi, only the directory
    itself counts, and not those above it, except for skills that agents share.
    """
    path = Path(os.path.realpath(cwd))
    folder = path / ".ppi"
    warnings = guidance.warnings
    resources: list[Resource] = []
    problem = None

    def add(kind: ResourceKind, paths: Iterable[Path]) -> None:
        resources.extend(Resource(kind, item) for item in paths)

    # What can do the most comes first, because the question names only some of them.
    # The user can keep the own files in a project, and link to them. A link in the
    # project says nothing.
    is_own = is_same(folder, _global_folder()) and (
        not folder.is_symlink() or is_same(path, Path.home())
    )
    if not is_own:
        settings = folder / "settings.json"
        if with_settings and os.path.lexists(settings):
            add("settings", [settings])
        try:
            add("extension", find_extensions(folder / "extensions"))
        except PpiError as error:
            add("extension", [folder / "extensions"])
            problem = error
        add("skill", find_skills(folder / "skills", warnings))
    add("skill", find_shared_skills(path, warnings))
    if not is_own:
        add("prompt", find_templates(folder / "prompts", warnings))
        # Also if nothing uses them now, because the yes will count once something does.
        # That reads them itself, and says what is wrong with them.
        add("agent", find_templates(folder / "agents", []))
    links = guidance.load_instructions(_global_folder(), path, is_approved=False)
    add("instructions", links)
    return ProjectInfo(str(path), tuple(resources)), problem


def _file(path: Path) -> Path:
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
            and is_same(key, folder)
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
                if not is_same(key, place)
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
