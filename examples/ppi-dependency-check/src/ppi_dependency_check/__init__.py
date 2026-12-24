"""Tells whether the virtual environment of a project fits its pyproject.toml."""

import re
import tomllib
from importlib.metadata import distributions
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from ppi import (
    ExtensionAPI,
    ExtensionContext,
    ToolContext,
    ToolResultEvent,
    ToolResultPatch,
)


def check(project: Path) -> str:
    """Compare `project.dependencies` with what is installed in .venv."""
    config = project / "pyproject.toml"
    if not config.is_file():
        raise FileNotFoundError(f"There is no pyproject.toml in {project}.")
    with config.open("rb") as file:
        declared = tomllib.load(file).get("project", {}).get("dependencies")
    if declared is None:
        # Poetry can have them elsewhere, and a build backend can compute them.
        return "Nothing was checked: pyproject.toml has no static project.dependencies."
    folder = next(project.glob(".venv/lib/python*/site-packages"), None)
    if not folder:
        raise FileNotFoundError(f"There is no virtual environment in {project}/.venv.")
    # The Python of the project, because ppi can run with another one.
    about = project / ".venv" / "pyvenv.cfg"
    # uv writes version_info, and venv version.
    line = r"(?m)^version(?:_info)? *= *((\d+\.\d+)\.\d+\w*)"
    found = re.search(line, about.read_text("utf-8"))
    if not found:
        raise ValueError(f"{about} does not tell the version of Python.")
    python = {"python_full_version": found[1], "python_version": found[2]}
    installed = {
        canonicalize_name(one.name): one.version
        for one in distributions(path=[str(folder)])
        # An interrupted installation can leave an empty directory.
        if one.read_text("METADATA")
    }
    wanted = [Requirement(text) for text in declared]
    wanted = [one for one in wanted if not one.marker or one.marker.evaluate(python)]
    problems = []
    for one in wanted:
        version = installed.get(canonicalize_name(one.name))
        if version is None:
            problems.append(f"{one}: not installed")
        elif not one.specifier.contains(version, prereleases=True):
            problems.append(f"{one}: {version} is installed")
    if problems:
        return "These dependencies do not fit:\n" + "\n".join(problems)
    return f"All dependencies fit ({len(wanted)})."


def extension(pi: ExtensionAPI) -> None:
    @pi.register_tool
    def check_dependencies(ctx: ToolContext) -> str:
        """Check whether .venv fits project.dependencies, without extras and groups."""
        return check(Path(ctx.cwd))

    @pi.register_command("deps")
    def deps(args: str, ctx: ExtensionContext) -> None:
        """Check whether .venv fits project.dependencies, without extras and groups."""
        ctx.ui.notify(check(Path(ctx.cwd)))

    @pi.on("tool_result")
    def after_change(
        event: ToolResultEvent, ctx: ExtensionContext
    ) -> ToolResultPatch | None:
        """Tell the model at once when its change of pyproject.toml needs more work."""
        if event["toolName"] not in ("edit", "write") or event["isError"]:
            return None
        project = Path(ctx.cwd)
        if project / event["input"]["path"] != project / "pyproject.toml":
            return None
        try:
            result = check(project)
        except (OSError, ValueError) as error:
            result = str(error)
        return {"content": [*event["content"], {"type": "text", "text": result}]}
