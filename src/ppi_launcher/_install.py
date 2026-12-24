"""Builds the environment that has the agent and all packages, and switches to it."""

import argparse
import fcntl
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, files, version
from pathlib import Path
from types import FrameType
from zipfile import ZipFile

from ppi_launcher import (
    PackageError,
    agent_files,
    check_directories,
    current_environment,
    is_same,
    package_entries,
    package_path,
    package_paths,
    packages_folder,
    read_settings,
    settings_file,
    wanted,
)


def install_command(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="ppi install",
        description="Install a package, or install it again to pick up new extensions "
        "and dependencies. Its code runs with all the rights of your user account, "
        "now and whenever ppi starts, so install only what you trust.",
    )
    parser.add_argument("path", help="the directory of the package")
    given = parser.parse_args(arguments).path
    path = Path(os.path.abspath(os.path.expanduser(given)))
    # An empty variable in a script must not install the current directory.
    if not given or not path.is_dir():
        raise PackageError(
            f"There is no directory {given!r}. Give the path of one that holds a "
            "Python package."
        )
    _say(
        f"Installing {path}. Its code runs with all the rights of your user account, "
        "now and whenever ppi starts."
    )
    try:
        names = _install(path)
    except KeyboardInterrupt:
        _say("Interrupted. Nothing was changed.")
        raise
    except (PackageError, OSError) as error:
        raise PackageError(
            f"{error}\n{path} was not installed. Nothing was changed."
        ) from error
    # The install must not fail because stdout cannot show the path.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")
    print(
        f"Installed {path} with: {', '.join(names)}. "
        "Restart ppi where it is running to use it."
    )
    return 0


def renew_environment() -> Path:
    """For when the list of packages was edited, or the agent was updated."""
    with _lock():
        paths = package_paths(package_entries(read_settings()))
        # Another process may have done it while we waited.
        if environment := current_environment(paths):
            return environment
        _say("Preparing the environment for your packages.")
        try:
            with _new_environment(paths) as environment:
                _point_to(environment.name)
        except PackageError as error:
            raise PackageError(
                f"{error}\nppi cannot start with your packages. Fix the cause, or "
                f'remove the package from "packages" in {settings_file()}.'
            ) from error
        return environment


def _install(path: Path) -> list[str]:
    """Install the package, and return the names of its extensions."""
    with _lock():
        # Before the work, and because replacing the file would work all the same.
        if settings_file().exists() and not os.access(settings_file(), os.W_OK):
            raise PackageError(
                f"{settings_file()} is read-only, so the package cannot be added to it."
            )
        settings = read_settings()
        entries = _with_package(package_entries(settings), path)
        with _new_environment(package_paths(entries)) as new:
            # The user may have edited the file in the meantime.
            settings = read_settings()
            old_entries = package_entries(settings)
            settings["packages"] = _with_package(old_entries, path)
            is_new = settings["packages"] != old_entries
            _switch(new, settings if is_new else None)
        record = json.loads((new / "ppi.json").read_text(encoding="utf-8"))
        found = record["extensions"].items()
        return next(names for place, names in found if is_same(Path(place), path))


def _with_package(entries: list[str], path: Path) -> list[str]:
    # Relative, as in pi.
    new = os.path.relpath(path, settings_file().parent)
    same = [is_same(package_path(entry), path) for entry in entries]
    if True not in same:
        return [*entries, new]
    index = same.index(True)
    if package_path(entries[index]) == path:
        return entries
    return [*entries[:index], new, *entries[index + 1 :]]


@contextmanager
def _lock() -> Generator[None]:
    """Only one process at a time changes the settings and the environment."""
    packages_folder().parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    packages_folder().mkdir(mode=0o700, exist_ok=True)
    with open(packages_folder() / "lock", "wb") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            _say("Waiting for another ppi that is installing packages.")
            fcntl.flock(file, fcntl.LOCK_EX)
        yield


@contextmanager
def _new_environment(paths: list[Path]) -> Generator[Path]:
    """Build and check an environment. It is deleted again if anything fails.

    It holds this same agent, so that packages cannot replace it, and all packages are
    resolved together, so that they cannot break each other. The caller switches to it,
    which no signal interrupts.
    """
    check_directories(paths)
    for path in paths:
        if "#" in str(path):
            raise PackageError(
                f'uv cannot install from a path with a "#": {path}. Rename the directory.'
            )
    # shortcut: environments that were in use before stay on disk, because a running
    # agent may need them, and so does one that SIGKILL left unfinished. Delete the
    # unused ones when packages are managed (ticket 17).
    environment = Path(tempfile.mkdtemp(prefix="env-", dir=packages_folder()))
    python = str(environment / "bin" / "python")
    # Under nohup a signal is ignored, and has to stay so.
    handlers = {
        number: handler
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
        if (handler := signal.getsignal(number)) != signal.SIG_IGN
    }
    try:
        for number in handlers:
            signal.signal(number, _interrupt)
        _uv("venv", "--quiet", "--python", sys.executable, str(environment))
        with tempfile.TemporaryDirectory() as folder:
            agent = _agent_wheel(Path(folder))
            _uv(
                *("pip", "install", "--python", python),
                # A package under development may name another place to get it from.
                *("--no-sources-package", "ppi-agent"),
                f"ppi-agent @ {agent.as_uri()}",
                # As addresses, because uv gives some characters of a path a meaning.
                *(f"--editable={path.as_uri()}" for path in paths),
            )
        _run(
            [python, "-I", "-m", "ppi_launcher._managed", json.dumps(wanted(paths))],
            "The new environment does not work, see above.",
        )
        # The code of a package can end the check early.
        if not (environment / "ppi.json").exists():
            raise PackageError("A package ended the process when it was imported.")
        # The rest takes no time, so it is too late to stop.
        for number in handlers:
            signal.signal(number, signal.SIG_IGN)
        yield environment
    except BaseException:
        shutil.rmtree(environment, ignore_errors=True)
        raise
    finally:
        for number, handler in handlers.items():
            signal.signal(number, handler)


def _interrupt(number: int, _: FrameType | None) -> None:
    raise KeyboardInterrupt(number)


def _agent_wheel(folder: Path) -> Path:
    """Pack this agent as it is installed here.

    That needs no network, and works for every way to install it. A checkout is
    installed as a file with its path, so the copy uses the same checkout.
    """
    path = folder / f"ppi_agent-{version('ppi-agent')}-py3-none-any.whl"
    parts = agent_files()
    if not parts:
        raise PackageError(
            "ppi does not know its own files. Install ppi-agent again with uv or pip."
        )
    with ZipFile(path, "w") as wheel:
        for part in parts:
            wheel.writestr(str(part), part.read_binary())
        info = next(part.parent for part in parts if part.name == "METADATA")
        record = "".join(f"{part},,\n" for part in [*parts, info / "RECORD"])
        wheel.writestr(f"{info}/RECORD", record)
    return path


def _uv(*arguments: str) -> None:
    # The one that ppi depends on. The PATH may have none, or an older one.
    try:
        found = [file for file in files("uv") or () if file.name == "uv"]
    except PackageNotFoundError:
        found = []
    if not found:
        raise PackageError("uv is missing. Install ppi-agent again with uv or pip.")
    _run([str(found[0].locate()), *arguments], "uv failed, see above.")


def _run(command: list[str], failure: str) -> None:
    # Neither the current directory nor a project that these name may choose where
    # packages come from, with a uv.toml or pyproject.toml.
    projects = ("UV_PROJECT", "UV_WORKING_DIR", "UV_WORKING_DIRECTORY")
    environment = {
        name: value for name, value in os.environ.items() if name not in projects
    }
    result = subprocess.run(
        command,
        cwd=packages_folder(),
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode:
        raise PackageError(failure)


def _switch(environment: Path, settings: dict[str, object] | None) -> None:
    """Use the environment and save the settings, or do neither.

    If we are killed in between, the two do not fit, and the next start repairs that.
    """
    # Through a link, because the file may be kept somewhere else.
    path = settings_file().resolve()
    link = packages_folder() / "current"
    before = os.readlink(link) if link.is_symlink() else None
    draft = _draft(path, settings) if settings else None
    _point_to(environment.name)
    if draft:
        try:
            draft.replace(path)
        except OSError:
            draft.unlink(missing_ok=True)
            if before:
                _point_to(before)
            else:
                link.unlink()
            raise


def _draft(path: Path, settings: dict[str, object]) -> Path:
    """The new content of the file, in a file next to it."""
    text = json.dumps(settings, indent=2, ensure_ascii=False) + "\n"
    descriptor, name = tempfile.mkstemp(prefix=".settings-", dir=path.parent)
    try:
        with open(descriptor, "wb") as file:
            if path.exists():
                os.fchmod(descriptor, path.stat().st_mode & 0o7777)
            # Half of a surrogate pair is valid in JSON only if it is escaped.
            file.write(text.encode("utf-8", "backslashreplace"))
            file.flush()
            os.fsync(descriptor)
    except BaseException:
        os.unlink(name)
        raise
    return Path(name)


def _point_to(name: str) -> None:
    link = packages_folder() / "current"
    # The lock is held, so nobody else uses this name.
    draft = packages_folder() / "next"
    draft.unlink(missing_ok=True)
    draft.symlink_to(name)
    draft.replace(link)


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)
