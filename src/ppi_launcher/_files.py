"""Finds code in an environment that hides other code. Nothing of it is imported."""

import csv
import json
import os
from collections.abc import Iterator
from importlib.machinery import all_suffixes
from importlib.metadata import Distribution, distributions
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit
from urllib.request import url2pathname

_BESIDE = {
    *("__init__", "__main__", "setup", "conftest", "noxfile"),
    *("test", "tests", "doc", "docs", "example", "examples", "benchmarks"),
    *("build", "dist", "venv", "node_modules"),
}
"""What many projects have beside their modules, and also install by mistake.

Nobody imports it from there, so a conflict about it would only be in the way.
"""


class _Part(NamedTuple):
    """A module or another file of a distribution."""

    owner: str
    place: str
    """The directory where Python looks for it."""
    file: str
    content: str | None
    """Two parts with the same are equal. None if that is not known."""
    is_whole: bool
    """Whether a directory of the same name next to it could not be imported."""


def site_of(environment: Path) -> Path:
    return next(environment.glob("lib/python*/site-packages"))


def hidden_code(environment: Path) -> str | None:
    """Two distributions of which one replaces or hides code of the other, or None.

    An installer overwrites files without a word, and what is lost can be a permission
    gate or a part of the agent.
    """
    site = site_of(environment)
    ignores_case = (site.parent / "SITE-PACKAGES").exists()
    parts: dict[str, list[_Part]] = {}
    for package in sorted(distributions(path=[str(site)]), key=lambda one: one.name):
        for found in (_installed(package, site), _linked(package, site)):
            for name, part in found:
                key = name.casefold() if ignores_case else name
                parts.setdefault(key, []).append(part)
    for name, same in parts.items():
        steps = name.split("/")
        above = ["/".join(steps[:count]) for count in range(1, len(steps))]
        for part in same:
            for other in same:
                if other.owner != part.owner and (
                    part.content is None or part.content != other.content
                ):
                    return _explained(name, part, other)
            for parent in above:
                for other in parts.get(parent, ()):
                    # In one place, packages may add modules to each other's directories.
                    if other.owner != part.owner and (
                        other.is_whole or other.place != part.place
                    ):
                        return _explained(parent, part, other)
    return None


def _explained(name: str, one: _Part, other: _Part) -> str:
    if one.file == other.file:
        what = f"the file {one.file}, and one would replace the other"
    else:
        module = name.replace("/", ".")
        what = (
            f'code for the module "{module}", and Python would find only one of them: '
            f"{one.file} and {other.file}"
        )
    text = (
        f"{one.owner} and {other.owner} cannot be installed together. Both have {what}."
    )
    if {one.owner, other.owner} == {"ppi", "ppi-agent"}:
        return (
            f"{text} The distribution ppi is another project. A package that needs this "
            "agent has to depend on ppi-agent, although it imports ppi."
        )
    return f"{text} One of them has to give it another name."


def _module(file: str) -> str | None:
    """The name under which Python imports the file."""
    return next(
        (file.removesuffix(end) for end in all_suffixes() if file.endswith(end)), None
    )


def _listed(package: Distribution) -> Iterator[tuple[str, str]]:
    """The files with their hashes. `package.files` looks for each one, which is slow."""
    for file, content, *_ in csv.reader(
        (package.read_text("RECORD") or "").splitlines()
    ):
        yield file, content


def _installed(package: Distribution, site: Path) -> Iterator[tuple[str, _Part]]:
    owner = package.name  # Each time, it reads all metadata.
    for file, content in _listed(package):
        *folders, name = file.split("/")
        # Commands and manuals lie outside. Those of two packages may have one name, as
        # with fastapi and fastapi-cli, and extensions do not depend on them.
        if file.startswith("/") or ".." in folders or name.endswith(".pyc"):
            continue
        module = _module(name)
        if not folders and module is None and not name.endswith(".pth"):
            continue  # Such as a LICENSE, which nobody reads there.
        if module == "__init__" and folders:
            path = folders
        else:
            path = [*folders, module or name]
        if path[0] in _BESIDE:
            continue
        is_whole = module not in (None, "__init__")
        part = _Part(owner, str(site), file, content or None, is_whole)
        yield "/".join(path), part


def _linked(package: Distribution, site: Path) -> Iterator[tuple[str, _Part]]:
    """The modules of a working copy, which stay where they are.

    shortcut: those of build tools that install code to find them, other than setuptools
    with its usual layout, are not found. Ask that code when somebody uses such a tool.
    """
    folders: list[Path] = []
    for name, _ in _listed(package):
        if name.endswith(".pth") and "/" not in name:
            text = (site / name).read_text("utf-8", errors="replace")
            for line in text.splitlines():
                if line.strip() and not line.startswith(("#", "import ", "import\t")):
                    folders.append(site / line.strip())
    origin = json.loads(package.read_text("direct_url.json") or "{}")
    names: set[str] | None = None
    if origin.get("dir_info", {}).get("editable"):
        # Only setuptools writes it. For a flat layout it has code instead of a path.
        if declared := package.read_text("top_level.txt"):
            names = set(declared.split())
            folders = folders or [Path(url2pathname(urlsplit(origin["url"]).path))]
    owner = package.name
    for folder in folders:
        for name, file in _modules(folder):
            if names is None or name.partition("/")[0] in names:
                content = os.path.realpath(file)
                part = _Part(owner, str(folder), str(file), content, True)
                yield name, part


def _modules(folder: Path, above: str = "") -> Iterator[tuple[str, Path]]:
    """The modules and packages, and those in directories that are no package."""
    try:
        entries = sorted(folder.iterdir())
    except OSError:
        return  # Python ignores it too.
    for path in entries:
        name = path.name if path.is_dir() else _module(path.name)
        if not name or not name.isidentifier() or path.suffix == ".pyc":
            continue
        if not above and name in _BESIDE:
            continue
        if not path.is_dir():
            yield above + name, path
        elif (path / "__init__.py").is_file():
            yield above + name, path / "__init__.py"
        elif not path.is_symlink():  # It could lead back.
            yield from _modules(path, f"{above}{name}/")
