"""What an installed distribution provides as a package. None of its code is imported."""

import re
from importlib.metadata import Distribution, EntryPoint, distributions
from importlib.util import find_spec
from pathlib import Path

EXTENSIONS = "ppi.extensions"
SKILLS = "ppi.skills"
PROMPTS = "ppi.prompts"
_GROUPS = (EXTENSIONS, SKILLS, PROMPTS)


def contents(package: Distribution) -> list[EntryPoint]:
    """The entry points for ppi. Those of skills and prompt templates name a directory."""
    return [entry for entry in package.entry_points if entry.group in _GROUPS]


def wrong_value(entry: EntryPoint) -> str | None:
    """What is wrong with the value, which the build tools do not check."""
    if entry.group == EXTENSIONS:
        if entry.pattern.match(entry.value):
            return None
        needs = 'a function, as in "my_package:extension"'
    else:
        if re.fullmatch(r"[^\W\d]\w*(\.\w+)*", entry.value):
            return None
        needs = (
            "a directory inside of a Python package, with dots and without a path, as in "
            f'"my_package.{entry.group.removeprefix("ppi.")}"'
        )
    return (
        f'The entry point "{entry.name}" in the group "{entry.group}" has the value '
        f'"{entry.value}". It has to name {needs}.'
    )


def find_packages() -> list[str]:
    """The names of the packages for ppi in the environment that this process runs in.

    Every installed distribution that provides something counts, also one that is there
    only because another one needs it.
    """
    return sorted({package.name for package in distributions() if contents(package)})


def folder_of(entry: EntryPoint) -> Path | None:
    """The directory that `my_package.skills` names, or None if there is none.

    The files of a distribution are not listed where it is installed from a working copy.
    """
    top, *rest = entry.module.split(".")
    try:
        spec = find_spec(top)
    except ValueError:
        return None
    folders = spec.submodule_search_locations if spec else None
    return next(
        (path for folder in folders or () if (path := Path(folder, *rest)).is_dir()),
        None,
    )
