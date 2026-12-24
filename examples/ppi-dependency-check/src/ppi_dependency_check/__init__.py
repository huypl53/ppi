"""Tells whether the virtual environment of a project fits its pyproject.toml."""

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
    """Compare `dependencies` in pyproject.toml with what is installed in .venv."""
    with (project / "pyproject.toml").open("rb") as file:
        declared = tomllib.load(file).get("project", {}).get("dependencies", [])
    folder = next(project.glob(".venv/lib/python*/site-packages"), None)
    if not folder:
        raise FileNotFoundError(f"There is no virtual environment in {project}/.venv.")
    installed = {
        canonicalize_name(found.name): found.version
        for found in distributions(path=[str(folder)])
    }
    # That of the project, because ppi can run with another one.
    python = {"python_version": folder.parent.name.removeprefix("python")}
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
        """Check whether .venv has the dependencies that pyproject.toml declares."""
        return check(Path(ctx.cwd))

    @pi.register_command("deps")
    def deps(args: str, ctx: ExtensionContext) -> None:
        """Check whether .venv has the dependencies that pyproject.toml declares."""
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
