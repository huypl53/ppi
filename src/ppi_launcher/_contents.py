"""What an installed distribution provides as a package. None of its code is imported."""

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
