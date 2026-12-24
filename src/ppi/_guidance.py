"""The texts that steer the model: instruction files, skills and prompt templates.

They are found, read and put into words as in pi.
"""

import os
import re
import stat
from collections.abc import Collection, Iterable, Iterator, Sequence
from contextlib import suppress
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Literal

from ppi._front_matter import split_front_matter
from ppi._types import ExtensionError

_INSTRUCTIONS = (
    "AGENTS.override.md",
    "AGENTS.md",
    "AGENTS.MD",
    "CLAUDE.md",
    "CLAUDE.MD",
)
"""The first one of a directory that can be read counts."""

MAX_BYTES = 1_000_000
"""The size of a file, which is more than most models can read at once."""

MAX_PATHS = 10_000
"""How much is looked at below one directory of skills, where links can lead anywhere."""


type ResourceKind = Literal["settings", "extension", "skill", "prompt", "instructions"]


@dataclass(frozen=True)
class Resource:
    """A file that ppi has found in one of its directories."""

    kind: ResourceKind
    path: Path


@dataclass(frozen=True)
class _Instructions:
    path: Path
    content: str


@dataclass(frozen=True)
class _Skill:
    name: str
    description: str
    path: Path
    is_hidden: bool
    """Whether only the user can start it, and the model is not told of it."""


@dataclass(frozen=True)
class _Template:
    name: str
    description: str
    content: str
    path: Path


# Finding them, without reading any


def find_skills(
    root: Path, warnings: list[str], *, is_shared: bool = False
) -> list[Path]:
    """The files of the skills below a directory.

    A directory with a `SKILL.md` is one skill. Of other Markdown files, those directly in
    `root` count too, but if it is `is_shared` with other agents, only those further down.
    """
    found: list[Path] = []
    seen: set[tuple[int, int]] = set()
    left = [root]
    budget = MAX_PATHS
    while left:
        path = left.pop()
        if not (budget := budget - 1):
            warnings.append(
                f"Not all of {root} was searched for skills, because it holds more than "
                f"{MAX_PATHS:,} files. Keep only skills there."
            )
            break
        try:
            info = os.stat(path)
            if not stat.S_ISDIR(info.st_mode):
                if (
                    stat.S_ISREG(info.st_mode)
                    and path.suffix == ".md"
                    and (path.parent == root) != is_shared
                ):
                    found.append(path)
                continue
            if (info.st_dev, info.st_ino) in seen:
                continue
            seen.add((info.st_dev, info.st_ino))
            if (path / "SKILL.md").is_file():
                found.append(path / "SKILL.md")
                continue
            # shortcut: a .gitignore in there is not read, as pi does. Do that when
            # somebody keeps files there that must not count.
            left += sorted(
                (
                    entry
                    for entry in path.iterdir()
                    if not entry.name.startswith(".") and entry.name != "node_modules"
                ),
                reverse=True,
            )
        except OSError as error:
            _warn_about_folder(path, error, warnings)
    return found


def find_templates(folder: Path, warnings: list[str]) -> list[Path]:
    try:
        return sorted(
            path
            for path in folder.iterdir()
            if path.suffix == ".md"
            and not path.name.startswith(".")
            and os.path.isfile(path)
        )
    except OSError as error:
        _warn_about_folder(folder, error, warnings)
        return []


def _warn_about_folder(path: Path, error: OSError, warnings: list[str]) -> None:
    # As in pi, a link to nowhere is like a file that is not there.
    if isinstance(error, PermissionError):
        warnings.append(f"Could not look into {path}: {_why(error)}.")


def find_shared_skills(cwd: Path, warnings: list[str]) -> Iterator[Path]:
    """The skills of the project that lie in an `.agents` directory, the closest first."""
    own = Path.home() / ".agents" / "skills"
    for folder in _up_to(cwd, _repository(cwd)):
        path = folder / ".agents" / "skills"
        # By identity: macOS finds a directory in any case and Unicode form.
        is_own = all(map(os.path.exists, (path, own))) and os.path.samefile(path, own)
        if not is_own:
            yield from find_skills(path, warnings, is_shared=True)


def find_linked_instructions(cwd: Path) -> Iterator[Path]:
    """The instruction files of the project that are links to a place outside of it.

    Instructions need no approval, but a cloned repository must not get any file of the
    user sent to the provider.
    """
    root = _repository(cwd) or cwd
    for folder in _up_to(cwd, root):
        for path in _instructions_in(folder):
            if Path(os.path.realpath(path)).is_relative_to(root):
                break
            yield path


def _instructions_in(folder: Path) -> list[Path]:
    # By identity, because on macOS both spellings of a name find the same file.
    found: dict[object, Path] = {}
    for name in _INSTRUCTIONS:
        with suppress(OSError):
            info = os.stat(folder / name)
            if stat.S_ISREG(info.st_mode):
                found.setdefault((info.st_dev, info.st_ino), folder / name)
    return list(found.values())


def _up_to(cwd: Path, last: Path | None) -> Iterator[Path]:
    for folder in (cwd, *cwd.parents):
        yield folder
        if folder == last:
            break


def _repository(cwd: Path) -> Path | None:
    return next(
        (path for path in (cwd, *cwd.parents) if os.path.lexists(path / ".git")), None
    )


def _main_checkout(worktree: Path) -> Path | None:
    """Where the repository of a Git worktree is, if the worktree lies inside of it."""
    try:
        if not (worktree / ".git").is_file():
            return None
        kind, _, target = _read(worktree / ".git").strip().partition("gitdir: ")
        folder = worktree / target
        if kind or not (folder / "HEAD").exists():
            return None
        common = folder / _read(folder / "commondir").strip()
    except (OSError, ValueError):
        return None
    main = Path(os.path.realpath(common)).parent
    is_inside = main != worktree and worktree.is_relative_to(main)
    # Not for a bare repository, whose directory holds no files of its own.
    is_checkout = os.path.realpath(main / ".git") == os.path.realpath(common)
    return main if is_inside and is_checkout else None


# Reading them


def _read(path: Path) -> str:
    def open_file(name: str, flags: int) -> int:
        # A pipe would block us for ever.
        return os.open(name, flags | os.O_NONBLOCK)

    with open(path, "rb", opener=open_file) as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise ValueError("it is no regular file")
        data = file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError(f"it is larger than {MAX_BYTES // 1_000_000} MB")
    return data.decode("utf-8", errors="replace").removeprefix("\ufeff")


def _why(error: OSError | ValueError) -> str:
    return (error.strerror if isinstance(error, OSError) else None) or str(error)


class Guidance:
    """What a session tells the model, as of the last start or reload."""

    def __init__(self) -> None:
        self.warnings: list[str] = []
        """What was left out, and why."""
        self._instructions: list[_Instructions] = []
        self._skills: dict[str, _Skill] = {}
        self._templates: dict[str, _Template] = {}

    def load_instructions(
        self, user: Path, cwd: Path, not_approved: Collection[Path]
    ) -> None:
        """Those in the directory `user`, and then from the root down to `cwd`."""
        repository, own_name = _repository(cwd), ""
        main = _main_checkout(repository) if repository else None
        first = self._read_instructions(user, ())
        found: list[_Instructions] = []
        seen = {os.path.realpath(first.path)} if first else set()
        for folder in (cwd, *cwd.parents):
            if not (one := self._read_instructions(folder, not_approved)):
                continue
            if folder == repository:
                own_name = one.path.name
            if folder == main and one.path.name == own_name:
                # The worktree has its own version of this file.
                continue
            if (place := os.path.realpath(one.path)) not in seen:
                seen.add(place)
                found.insert(0, one)
        self._instructions = [*([first] if first else []), *found]

    def _read_instructions(
        self, folder: Path, not_approved: Collection[Path]
    ) -> _Instructions | None:
        for path in _instructions_in(folder):
            if path in not_approved:
                continue
            try:
                return _Instructions(path, _read(path))
            except (OSError, ValueError) as error:
                self.warnings.append(
                    f"The instructions in {path} were left out: {_why(error)}."
                )
        return None

    def load_skills(self, paths: Iterable[Path]) -> None:
        """The first one of a name counts."""
        seen: set[str] = set()
        for path in paths:
            if (place := os.path.realpath(path)) in seen:
                continue
            seen.add(place)
            is_declared = path.name == "SKILL.md"
            try:
                fields, _ = split_front_matter(_read(path))
                description = fields.get("description")
                if not isinstance(description, str) or not description.strip():
                    raise ValueError(
                        "its front matter has no description. Say there when to use it"
                    )
            except (OSError, ValueError) as error:
                # As in pi, any other Markdown file may just not be a skill.
                if is_declared:
                    self.warnings.append(
                        f"The skill in {path} was left out: {_why(error)}."
                    )
                continue
            name = fields.get("name")
            if not isinstance(name, str) or not name:
                name = path.parent.name
            skill = _Skill(
                name,
                description,
                path,
                fields.get("disable-model-invocation") is True,
            )
            if other := self._skills.get(name):
                self._warn_about_name(f'skill "{name}"', path, other.path)
            else:
                self._skills[name] = skill

    def load_templates(self, paths: Iterable[Path]) -> None:
        """The first one of a name counts."""
        for path in paths:
            try:
                if re.search(r"\s", path.stem):
                    raise ValueError(
                        "a command cannot have white space in its name. Rename the file"
                    )
                fields, content = split_front_matter(_read(path))
            except (OSError, ValueError) as error:
                self.warnings.append(
                    f"The prompt template in {path} was left out: {_why(error)}."
                )
                continue
            description = fields.get("description")
            if not isinstance(description, str) or not description:
                line = next(filter(str.strip, content.split("\n")), "")
                description = line if len(line) <= 60 else f"{line[:60]}..."
            hint = fields.get("argument-hint")
            if isinstance(hint, str) and hint:
                description = f"{hint} — {description}"
            template = _Template(path.stem, description, content, path)
            if other := self._templates.get(path.stem):
                self._warn_about_name(f"prompt template /{path.stem}", path, other.path)
            else:
                self._templates[path.stem] = template

    def _warn_about_name(self, what: str, path: Path, other: Path) -> None:
        self.warnings.append(
            f"The {what} in {path} was left out, because {other} has the same name."
        )

    # Using them

    def sections(self, tools: Collection[str]) -> dict[str, str | None]:
        """The parts of the system prompt that tell of them."""
        sections: dict[str, str | None] = {}
        if self._instructions:
            files = (
                f'<project_instructions path="{one.path}">\n{one.content}\n'
                "</project_instructions>"
                for one in self._instructions
            )
            text = "\n\n".join(
                ["Project-specific instructions and guidelines:", *files]
            )
            sections["project_context"] = (
                f"<project_context>\n{text}\n</project_context>"
            )
        reader = next((name for name in ("read", "bash") if name in tools), None)
        skills = [skill for skill in self._skills.values() if not skill.is_hidden]
        if reader and skills:
            how = "the read tool" if reader == "read" else "bash"
            lines = [
                "The following skills provide specialized instructions for specific "
                "tasks.",
                f"Use {how} to load a skill's file when the task matches its "
                "description.",
                "Resolve relative paths against the skill's directory (parent of "
                "SKILL.md). Use absolute paths in tool calls.",
                "",
                "<available_skills>",
            ]
            for skill in skills:
                lines += [
                    "  <skill>",
                    f"    <name>{_escape(skill.name)}</name>",
                    f"    <description>{_escape(skill.description)}</description>",
                    f"    <location>{_escape(str(skill.path))}</location>",
                    "  </skill>",
                ]
            text = "\n".join([*lines, "</available_skills>"])
            sections["skills"] = f"<skills>\n{text}\n</skills>"
        return sections

    def commands(self) -> list[tuple[str, str, Resource]]:
        """The name of each command, with its description and its file."""
        templates = [
            (one.name, one.description, Resource("prompt", one.path))
            for one in self._templates.values()
        ]
        skills = [
            (f"skill:{one.name}", one.description, Resource("skill", one.path))
            for one in self._skills.values()
            if not re.search(r"\s", one.name)
        ]
        return [*skills, *templates]

    def expand(self, text: str) -> str:
        """What the model gets for a text of the user that can call one of them.

        The body of a skill is only read now. Raises an ExtensionError if that fails.
        """
        match = re.fullmatch(r"/(\S+)(?:\s+(.*))?", text, re.DOTALL)
        name, arguments = (match[1], match[2] or "") if match else ("", "")
        kind, _, short = name.partition("skill:")
        if not kind and (skill := self._skills.get(short)):
            try:
                _, content = split_front_matter(_read(skill.path))
            except (OSError, ValueError) as error:
                raise ExtensionError(
                    str(skill.path), f"command /{name}", error
                ) from error
            block = (
                f'<skill name="{skill.name}" location="{skill.path}">\n'
                f"References are relative to {skill.path.parent}.\n\n"
                f"{content.strip()}\n</skill>"
            )
            arguments = arguments.strip()
            return f"{block}\n\n{arguments}" if arguments else block
        if template := self._templates.get(name):
            return _fill_in(template.content, _split_arguments(arguments))
        return text


def _escape(text: str) -> str:
    return escape(text).replace("&#x27;", "&apos;")


def _split_arguments(text: str) -> list[str]:
    """Like a shell, but only a quote at the start of an argument that ends is one."""
    pattern = (
        r'"((?:[^"\\]|\\"|\\(?!"))*)"(\S*)|'
        r"'((?:[^'\\]|\\'|\\(?!'))*)'(\S*)|(\S+)"
    )
    arguments = []
    for match in re.finditer(pattern, text):
        if match[1] is not None:
            arguments.append(match[1].replace('\\"', '"') + match[2])
        elif match[3] is not None:
            arguments.append(match[3].replace("\\'", "'") + match[4])
        else:
            arguments.append(match[5])
    return arguments


_PLACEHOLDER = re.compile(
    r"\$\{([0-9]+|ARGUMENTS|@):-([^}]*)\}|\$\{@:([0-9]+)(?::([0-9]+))?\}|"
    r"\$(ARGUMENTS|@|[0-9]+)"
)


def _fill_in(content: str, arguments: Sequence[str]) -> str:
    everything = " ".join(arguments)

    def value(match: re.Match[str]) -> str:
        name, default, start, length, simple = match.groups()
        if start:
            first = max(_number(start) - 1, 0)
            last = first + _number(length) if length else None
            return " ".join(arguments[first:last])
        name = name or simple
        if name in ("ARGUMENTS", "@"):
            found = everything
        else:
            index = _number(name)
            found = arguments[index - 1] if 0 < index <= len(arguments) else ""
        return found or default or ""

    return _PLACEHOLDER.sub(value, content)


def _number(digits: str) -> int:
    # Python refuses to read thousands of digits, and nobody has that many arguments.
    return int(digits[:9])
