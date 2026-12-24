"""The `ppi` command. It runs the agent in the environment that has the user's packages.

It imports only the standard library, and `ppi` itself only if there is no package. The
libraries that it finds here can be of other versions than those in that environment.
"""

import json
import os
import signal
import sys
from contextlib import nullcontext, suppress
from importlib.metadata import PackagePath, files
from pathlib import Path


class PackageError(Exception):
    """What is wrong with the packages, and how to fix it."""


def main() -> int:
    try:
        if sys.argv[1:2] == ["install"]:
            from ppi_launcher._install import install_command

            return install_command(sys.argv[2:])
        # Packages must not break these. As the only argument they cannot be a prompt or
        # the value of an option.
        is_help = sys.argv[1:] in (["--help"], ["-h"])
        paths = []
        if sys.argv[1:] != ["--version"]:
            with suppress(PackageError) if is_help else nullcontext():
                paths = _configured_packages()
        environment = current_environment(paths) if paths else None
        # The help lists the flags of packages, but does not install any for that.
        if environment or (paths and not is_help):
            if not environment:
                from ppi_launcher._install import renew_environment

                environment = renew_environment()
            python = str(environment / "bin" / "python")
            # Isolated, or it would import modules from the current directory.
            os.execv(python, [python, "-I", "-m", "ppi.cli", *sys.argv[1:]])
    except KeyboardInterrupt as error:
        # The install raises it for other signals too, and says which one it was.
        number = error.args[0] if error.args else signal.SIGINT
        # A shell script that runs us stops only if the signal ended us.
        signal.signal(number, signal.SIG_DFL)
        signal.raise_signal(number)
        return 1
    except (PackageError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    from ppi.cli import main as run_agent

    return run_agent()


def settings_file() -> Path:
    return Path.home() / ".ppi" / "settings.json"


def packages_folder() -> Path:
    return Path.home() / ".ppi" / "packages"


def read_settings() -> dict[str, object]:
    path = settings_file()
    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, NotADirectoryError):
        return {}
    except (OSError, ValueError, RecursionError) as error:
        raise PackageError(f"Could not use {path}: {error}") from error
    if not isinstance(settings, dict):
        raise PackageError(f"Could not use {path}: it must hold a JSON object.")
    return settings


def package_entries(settings: dict[str, object]) -> list[str]:
    """The packages as they are written in the settings."""
    entries = settings.get("packages", [])
    if isinstance(entries, list):
        texts = [entry for entry in entries if isinstance(entry, str) and entry]
        if len(texts) == len(entries):
            return texts
    raise PackageError(
        f'Could not use {settings_file()}: "packages" must be a list of paths.'
    )


def package_path(entry: str) -> Path:
    """As in pi, a relative path starts at the directory of the settings file."""
    path = os.path.join(settings_file().parent, os.path.expanduser(entry))
    return Path(os.path.normpath(path))


def package_paths(entries: list[str]) -> list[Path]:
    """The directories of the packages, each once, however often it is listed."""
    paths: list[Path] = []
    for path in map(package_path, entries):
        if not any(is_same(path, other) for other in paths):
            paths.append(path)
    return paths


def is_same(path: Path, other: Path) -> bool:
    """Also through a link, or in another case on a disk that ignores it."""
    try:
        return path.samefile(other)
    except OSError:
        return False


def _configured_packages() -> list[Path]:
    try:
        settings = read_settings()
    except PackageError:
        # The agent says so itself when it needs them, and `--help` works without.
        return []
    paths = package_paths(package_entries(settings))
    check_directories(paths)
    return paths


def check_directories(paths: list[Path]) -> None:
    for path in paths:
        if not path.is_dir():
            raise PackageError(
                f"The directory of the package {path} is gone. Put it back, or remove "
                f'the package from "packages" in {settings_file()}.'
            )


def current_environment(paths: list[Path]) -> Path | None:
    """The environment in use, unless it was made for other packages or another agent."""
    try:
        # Not the link itself, so that a running agent keeps the environment it has.
        environment = packages_folder() / os.readlink(packages_folder() / "current")
        text = (environment / "ppi.json").read_text(encoding="utf-8")
        record = json.loads(text)
    except (OSError, ValueError):
        return None
    # Its Python is a link, which breaks when that version of Python is uninstalled.
    is_usable = (environment / "bin" / "python").exists()
    return (
        environment if is_usable and record.items() >= wanted(paths).items() else None
    )


def wanted(paths: list[Path]) -> dict[str, object]:
    """What an environment is made for."""
    agent = [[str(file), file.hash and file.hash.value] for file in agent_files()]
    return {"agent": agent, "paths": list(map(str, paths))}


def agent_files() -> list[PackagePath]:
    """The files of the installed agent, without those that only installing it made.

    The version alone does not tell two checkouts apart, but the hashes of these do.
    """
    generated = ("INSTALLER", "REQUESTED", "RECORD", "direct_url.json")
    return sorted(
        file
        for file in files("ppi-agent") or ()
        if ".." not in file.parts
        and file.suffix != ".pyc"
        and file.name not in generated
        # uv notes there when and from what it built the agent.
        and file.name not in ("uv_cache.json", "uv_build.json")
    )
