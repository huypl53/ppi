"""Finds code in an environment that hides other code. Nothing of it is imported."""

import csv
import json
import os
import re
from collections.abc import Iterator
from importlib.machinery import all_suffixes
from importlib.metadata import Distribution, distributions
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit
from urllib.request import url2pathname

from ppi_launcher import normal_name
from ppi_launcher._contents import declared

_BESIDE = {
    *("__init__", "__main__", "setup", "conftest"),
    *("test", "tests", "doc", "docs", "example", "examples", "benchmarks"),
}
"""What many projects have beside their modules, and also install by mistake.

It counts only if an entry point for ppi names it.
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
    packages = sorted(distributions(path=[str(site)]), key=lambda one: one.name)
    entries = [entry.value for package in packages for entry in declared(package)]
    # A value can be wrong, which is explained later.
    names = [re.match(r"\w+", value) for value in ("ppi", "ppi_launcher", *entries)]
    vital = {name[0].casefold() for name in names if name}
    for package in packages:
        for found in (_installed(package, site, vital), _linked(package, site, vital)):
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


def _installed(
    package: Distribution, site: Path, vital: set[str]
) -> Iterator[tuple[str, _Part]]:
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
        # The module of pytest is made to give way to the distribution py.
        is_spare = path[0] in _BESIDE or (owner, file) == ("pytest", "py.py")
        if is_spare and path[0].casefold() not in vital:
            continue
        is_whole = module not in (None, "__init__")
        part = _Part(owner, str(site), file, content or None, is_whole)
        yield "/".join(path), part


def _linked(
    package: Distribution, site: Path, vital: set[str]
) -> Iterator[tuple[str, _Part]]:
    """The modules of a working copy, which stay where they are.

    shortcut: a line of a `.pth` file that runs code is not looked at. So the modules are
    not found if a build tool installs code to find them, other than setuptools with its
    usual layout. Ask that code when somebody uses such a tool.
    """
    folders: list[Path] = []
    for name, _ in _listed(package):
        if name.endswith(".pth") and "/" not in name:
            text = (site / name).read_text("utf-8", errors="replace")
            for line in text.splitlines():
                if line.strip() and not line.startswith(("#", "import ", "import\t")):
                    folders.append(site / line.strip())
    origin = json.loads(package.read_text("direct_url.json") or "{}")
    declared: set[str] = set()
    if origin.get("dir_info", {}).get("editable"):
        # Only setuptools writes it. For a flat layout it has code instead of a path.
        declared = set((package.read_text("top_level.txt") or "").split())
        if declared and not folders:
            folders = [Path(url2pathname(urlsplit(origin["url"]).path))]
            vital = vital & {name.casefold() for name in declared}
    owner = package.name
    for folder in folders:
        own = declared
        if not own and (folder / "pyproject.toml").exists():
            # The whole project, with scripts and other things that are not installed.
            own = {normal_name(owner).replace("-", "_")}
        for path in _entries(folder):
            name = _name(path)
            is_own = name not in _BESIDE and (not own or name in own)
            if is_own or name.casefold() in vital:
                for module, file in _modules(path, name):
                    content = os.path.realpath(file)
                    yield module, _Part(owner, str(folder), str(file), content, True)


def _entries(folder: Path) -> list[Path]:
    try:
        return sorted(path for path in folder.iterdir() if _name(path).isidentifier())
    except OSError:
        return []  # Python ignores it too.


def _name(path: Path) -> str:
    """The name under which Python imports a file or a directory, or an empty one."""
    if path.is_dir():
        return path.name
    return "" if path.suffix == ".pyc" else _module(path.name) or ""


def _modules(path: Path, name: str) -> Iterator[tuple[str, Path]]:
    """The module or package, or those in a directory that is no package."""
    if not path.is_dir():
        yield name, path
    elif (path / "__init__.py").is_file():
        yield name, path / "__init__.py"
    elif not path.is_symlink():  # It could lead back.
        for inner in _entries(path):
            yield from _modules(inner, f"{name}/{_name(inner)}")
