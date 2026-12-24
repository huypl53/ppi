"""Checks a new environment from the inside, and tells later which packages it has."""

import importlib
import json
import os
import sys
import traceback
from importlib.metadata import Distribution, EntryPoint, distributions
from pathlib import Path
from typing import TypedDict
from urllib.parse import urlsplit
from urllib.request import url2pathname

from ppi_launcher import (
    Installed,
    Package,
    PackageError,
    Record,
    is_same,
    normal_name,
    parse_package,
    read_record,
)
from ppi_launcher._contents import (
    EXTENSIONS,
    PROMPTS,
    SKILLS,
    contents,
    declared,
    folder_of,
    wrong_value,
)

_WHAT = {SKILLS: "skills", PROMPTS: "prompt templates"}


def installed_packages() -> list[str]:
    """The names of the user's packages, in the order of the settings.

    There are none outside of the managed environment, which may be that of a project.
    Their dependencies do not count, because the user did not choose them.
    """
    record = read_record(Path(sys.prefix))
    return [package["name"] for package in record["packages"]] if record else []


class _Origin(TypedDict, total=False):
    """The part that we need of the direct_url.json of a distribution."""

    url: str
    subdirectory: str
    vcs_info: dict[str, str]


def _origin(package: Distribution) -> _Origin:
    text = package.read_text("direct_url.json")
    return json.loads(text) if text else {}


def _is_from(package: Distribution, wanted: Package) -> bool:
    if wanted.kind == "pypi":
        return normal_name(package.name) == wanted.identity
    origin = _origin(package)
    url = origin.get("url", "")
    if wanted.kind == "path":
        path = url2pathname(urlsplit(url).path)
        return url.startswith("file:") and is_same(Package("path", path, path), wanted)
    # A dependency can come from another directory of the same repository.
    if "vcs_info" not in origin or "subdirectory" in origin:
        return False
    try:
        return is_same(parse_package(f"git:{url}", Path()), wanted)
    except PackageError:
        # A dependency can have an address that we do not accept.
        return False


def _check(
    folder: str, agent: list[list[str | None]], sources: list[str]
) -> str | None:
    """Write the record to `folder` if the agent and all extensions can be imported.

    Otherwise return what is wrong. The extensions are not started.
    """
    distributed = list(distributions())
    # First, because since Python 3.15 pydantic cannot be imported next to a wrong one.
    for package in distributed:
        if problem := _wrong_entry(package):
            return problem

    import ppi.cli  # noqa: F401

    packages: list[Installed] = []
    for source in sources:
        # A package that hangs is the last one that the user sees.
        print(f"Checking {source}", file=sys.stderr, flush=True)
        wanted = parse_package(source, Path())
        package = next((one for one in distributed if _is_from(one, wanted)), None)
        if not package:
            return f"{source} was not installed, although uv reported no error."
        if problem := _problem(package, wanted):
            return problem
        names = [one["name"] for one in packages]
        if package.name in names:
            other = sources[names.index(package.name)]
            return (
                f"{other} and {source} are both the package {package.name}. Remove one "
                "of them before you install the other one."
            )
        provides = [
            _WHAT.get(entry.group, entry.name)
            for entry in sorted(contents(package), key=lambda entry: entry.group)
        ]
        packages.append(
            {
                "name": package.name,
                "version": package.version,
                "commit": _origin(package).get("vcs_info", {}).get("commit_id"),
                "provides": list(dict.fromkeys(provides)),
            }
        )
    record: Record = {"agent": agent, "sources": sources, "packages": packages}
    Path(folder, "ppi.json").write_text(json.dumps(record), encoding="utf-8")
    return None


def _wrong_entry(package: Distribution) -> str | None:
    problem = next(filter(None, map(wrong_value, declared(package))), None)
    if not problem:
        try:
            _ = package.entry_points
        except ValueError as error:
            problem = f"This version of Python refuses an entry point: {error}."
    return problem and (
        f"The package {package.name} cannot be installed. {problem} It is declared in the "
        "pyproject.toml of that package."
    )


def _problem(package: Distribution, wanted: Package) -> str | None:
    is_path = wanted.kind == "path"
    file = f"{wanted.source}/pyproject.toml" if is_path else "its pyproject.toml"
    found = contents(package)
    if not found:
        return (
            f"{wanted.source} provides nothing for ppi: no extension, no skill and no "
            f"prompt template. A package declares them in {file}, such as:\n"
            f'[project.entry-points."{EXTENSIONS}"]\n'
            'my-extension = "my_module:extension"'
        )
    for entry in found:
        if entry.group != EXTENSIONS:
            if problem := _missing(entry):
                return (
                    f"The {_WHAT[entry.group]} of {wanted.source} are missing: {problem} "
                    f"Check the entry point in {file}, and that the build includes the "
                    "files."
                )
            continue
        what = f'The extension "{entry.name}" of {wanted.source}'
        try:
            function = entry.load()
        except (Exception, SystemExit) as error:  # noqa: BLE001, it can be anything
            return (
                f"{what} cannot be imported: {type(error).__name__}: {error}"
                f"{_place(error, file)}"
            )
        if not callable(function):
            return (
                f"{what} is not a function. In {file}, name the function that takes the "
                'ExtensionAPI, as in "my_module:extension".'
            )
    return None


def _missing(entry: EntryPoint) -> str | None:
    """Load the skills or prompt templates as a session does."""
    from ppi._guidance import Guidance, find_skills, find_templates

    guidance = Guidance()
    where = "directly in it"
    folder = folder_of(entry)
    if entry.group == SKILLS:
        where = "that are skills"
        if folder:
            guidance.load_skills(find_skills(folder, guidance.warnings))
    elif folder:
        guidance.load_templates(find_templates(folder, guidance.warnings))
    # A skill can have no command, and one with a command can be hidden from the model.
    if guidance.commands() or guidance.sections({"read"}):
        return None
    text = f'there is no directory "{entry.value}" with Markdown files {where}.'
    return " ".join([text, *guidance.warnings])


def _place(error: BaseException, file: str) -> str:
    """Where to look for the cause."""
    ours = (__file__, os.path.dirname(importlib.__file__), "<frozen importlib")
    for frame in reversed(traceback.extract_tb(error.__traceback__)):
        if not frame.filename.startswith(ours):
            return f" ({frame.filename}, line {frame.lineno})"
    if isinstance(error, ImportError | AttributeError):
        # None of the package's code ran, so what the entry point names does not exist.
        return f". Check the entry point in {file}."
    return ""


if __name__ == "__main__":
    problem = _check(sys.argv[1], *json.loads(sys.argv[2]))
    sys.exit(problem and f"error: {problem}")
