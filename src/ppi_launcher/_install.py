"""Builds the environment that has the agent and all packages, and switches to it."""

import argparse
import fcntl
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager, nullcontext, suppress
from importlib.metadata import PackageNotFoundError, distributions, files, version
from pathlib import Path
from types import FrameType
from typing import IO
from zipfile import ZipFile

from ppi_launcher import (
    Installed,
    Package,
    PackageError,
    Record,
    agent_files,
    check_directories,
    clean,
    current_environment,
    is_same,
    normal_name,
    package_entries,
    package_of,
    packages_folder,
    packages_of,
    parse_package,
    read_record,
    read_settings,
    removal,
    settings_file,
    wanted,
)
from ppi_launcher._files import hidden_code, site_of

CHECK_SECONDS = 300.0
"""How long all packages together may take to be imported. Some libraries are slow."""

_TRUST = "Its code runs with all the rights of your user account, now and whenever ppi starts."
_SOURCE = (
    "the path of a directory, pypi:NAME, pypi:NAME==VERSION, or the address of a git "
    "repository as in git:https://HOST/PATH, with @TAG or @BRANCH at the end if needed"
)


def manage(command: str, arguments: list[str]) -> int:
    """`ppi install`, `ppi list`, `ppi update` and `ppi remove`."""
    parser = argparse.ArgumentParser(prog=f"ppi {command}")
    if command == "list":
        parser.description = "List the installed packages."
        parser.parse_args(arguments)
        return _list()
    if command == "install":
        parser.description = (
            "Install a package, or install it again to pick up new extensions and "
            f"dependencies. {_TRUST} So install only what you trust."
        )
        parser.add_argument("source", help=_SOURCE)
    elif command == "remove":
        parser.description = "Remove a package."
        parser.add_argument("source", help="the package as `ppi list` shows it")
    else:
        parser.description = (
            "Get the newest versions of all packages and their dependencies, or of one "
            "package. One that was installed with a version or a tag stays at that."
        )
        parser.add_argument(
            "source", nargs="?", help="the package as `ppi list` shows it"
        )
    source = parser.parse_args(arguments).source
    package = None if source is None else _given(source)
    if command == "install" and package:
        if package.kind == "path" and not os.path.isdir(package.source):
            raise PackageError(
                f"There is no directory {source!r}. Give the path of one that holds a "
                "Python package, or write pypi:NAME or git:https://HOST/PATH."
            )
        _say(f"Installing {package.source}. {_TRUST}")
    try:
        if command == "install" and package:
            done = _install(package)
        elif command == "remove" and package:
            done = _remove(package)
        else:
            done = _update(package)
    except KeyboardInterrupt:
        _say("Interrupted. Nothing was changed.")
        raise
    except (PackageError, OSError) as error:
        raise PackageError(f"{error}\nNothing was changed.") from error
    _tell(f"{done} Restart ppi where it is running: it keeps what it started with.")
    return 0


def _given(source: str) -> Package:
    # An empty variable in a script must not mean the current directory.
    if not source:
        raise PackageError(f"The package is missing. Give {_SOURCE}.")
    return parse_package(source, Path.cwd())


def _list() -> int:
    packages = packages_of(package_entries(read_settings()))
    if not packages:
        _tell("No packages are installed.")
        return 0
    environment = current_environment(packages)
    record = read_record(environment) if environment else None
    if not record:
        _tell("\n".join(package.source for package in packages))
        _say("They are not ready. The next start of ppi prepares them.")
        return 0
    for package, installed in zip(packages, record["packages"], strict=True):
        provides = ", ".join(installed["provides"])
        _tell(f"{package.source}\n  {_version(installed)}: {provides}")
    return 0


def _version(installed: Installed) -> str:
    commit = f" ({installed['commit'][:10]})" if installed["commit"] else ""
    return f"{installed['name']} {installed['version']}{commit}"


def renew_environment() -> Path | None:
    """For when the list of packages was edited, or the agent was updated.

    Returns None if there are no packages any more.
    """
    with _lock():
        packages = packages_of(package_entries(read_settings()))
        # Another process may have done it while we waited.
        if not packages or (environment := current_environment(packages)):
            return environment if packages else None
        old = _current_record()
        _say("Preparing the environment for your packages.")
        try:
            with _new_environment(packages) as environment:
                _point_to(environment.name)
                _delete_unused()
        except PackageError as error:
            is_updated = old and old["agent"] != wanted([])[0]
            cause = "ppi was updated since they were installed. " if is_updated else ""
            commands = "\n".join(f"  {removal(package)}" for package in packages)
            raise PackageError(
                f"{error}\n{cause}ppi cannot start with your packages. Fix the cause, get "
                f"newer versions with `ppi update`, or remove what does not fit:\n{commands}"
            ) from error
        return environment


def _install(package: Package) -> str:
    def add(entries: list[str]) -> list[str]:
        same = [is_same(package_of(entry), package) for entry in entries]
        if True not in same:
            return [*entries, _entry(package)]
        index = same.index(True)
        if package_of(entries[index]).source == package.source:
            return entries
        return [*entries[:index], _entry(package), *entries[index + 1 :]]

    with _lock():
        record = _change(add, package)
    index = next(
        index
        for index, source in enumerate(record["sources"])
        if is_same(parse_package(source, Path()), package)
    )
    installed = record["packages"][index]
    provides = ", ".join(installed["provides"])
    # That of a working copy says nothing.
    version = "" if package.kind == "path" else f" ({_version(installed)})"
    return f"Installed {package.source}{version} with: {provides}."


def _update(package: Package | None) -> str:
    def keep(entries: list[str]) -> list[str]:
        found = _installed(entries, package)
        if package and found[0].source != package.source and package.kind != "path":
            raise PackageError(
                f"The package is installed as {found[0].source}. To get another version, "
                f"use: ppi install {shlex.quote(package.source)}"
            )
        return entries

    with _lock():
        old = _current_record()
        before = list(map(_version, old["packages"])) if old else []
        record = _change(keep, package, is_update=True)
    after = [
        version
        for version in map(_version, record["packages"])
        if version not in before
    ]
    if not after:
        return "No package has a newer version, but their dependencies may have."
    return f"Updated to {', '.join(after)}."


def _remove(package: Package) -> str:
    def drop(entries: list[str]) -> list[str]:
        _installed(entries, package)
        return [entry for entry in entries if not is_same(package_of(entry), package)]

    done = f"Removed {package.source}."
    with _lock():
        entries = package_entries(read_settings())
        problem = None
        if packages_of(drop(entries)):
            try:
                _change(drop)
                return done
            except (PackageError, OSError) as error:
                if _can_start(packages_of(entries)):
                    raise
                # Nothing works anyway. If two packages do not fit any more, only this way
                # the user can remove one after the other.
                problem = error
        _check_writable()
        with _on_signals(signal.SIG_IGN):
            settings = read_settings()
            settings["packages"] = drop(package_entries(settings))
            with _draft(settings) as draft:
                draft.replace(settings_file().resolve())
            if problem:
                _say(f"{problem}\nThe other packages do not work yet, see above.")
            else:
                (packages_folder() / "current").unlink(missing_ok=True)
                _delete_unused()
    return done


def _can_start(packages: list[Package]) -> bool:
    environment = current_environment(packages)
    if not environment:
        return False
    try:
        check_directories(packages)
        with _on_signals(_interrupt), tempfile.TemporaryDirectory() as folder:
            _check(environment, packages, Path(folder))
    except PackageError:
        return False
    return True


def _installed(entries: list[str], package: Package | None) -> list[Package]:
    """The packages, or those that are the same as this one. Raises if there are none."""
    packages = packages_of(entries)
    if not packages:
        raise PackageError("No packages are installed.")
    found = [one for one in packages if not package or is_same(package, one)]
    if package and not found:
        listed = "\n".join(f"  {other.source}" for other in packages)
        raise PackageError(f"{package.source} is not installed. These are:\n{listed}")
    return found


def _entry(package: Package) -> str:
    """As it is written in the settings."""
    if package.kind != "path":
        return package.source
    # Relative, as in pi.
    path = os.path.relpath(package.source, settings_file().parent)
    return f"./{path}" if ":" in path.partition("/")[0] else path


def _change(
    edit: Callable[[list[str]], list[str]],
    renewed: Package | None = None,
    *,
    is_update: bool = False,
) -> Record:
    """Switch to an environment for the edited list, and save that. The lock is held.

    `renewed` gets its newest version, and with `is_update` all do if it is None. The
    others stay as they are, if that is possible.
    """
    # Before the work, and because replacing the file would work all the same.
    _check_writable()
    packages = packages_of(edit(package_entries(read_settings())))
    with _new_environment(packages, renewed, is_update=is_update) as new:
        # The user may have edited the file in the meantime.
        settings = read_settings()
        old_entries = package_entries(settings)
        settings["packages"] = edit(old_entries)
        _switch(new, settings if settings["packages"] != old_entries else None)
        _delete_unused()
        record = read_record(new)
    assert record
    return record


def _check_writable() -> None:
    # Through a link. The new file is made next to the old one.
    path = settings_file().resolve()
    for place in (path, path.parent):
        if place.exists() and not os.access(place, os.W_OK):
            raise PackageError(
                f"{place} is read-only, so the list of packages in {settings_file()} "
                "cannot be changed. Make it writable for you."
            )


def _current_record() -> Record | None:
    return read_record(packages_folder() / "current")


def _delete_unused() -> None:
    """Delete environments that are not finished or in which no ppi runs any more."""
    with suppress(OSError):
        link = packages_folder() / "current"
        current = os.readlink(link) if link.is_symlink() else None
        for environment in packages_folder().glob("env-*"):
            if environment.name == current:
                continue
            with suppress(OSError), _unused(environment):
                shutil.rmtree(environment, ignore_errors=True)


@contextmanager
def _unused(environment: Path) -> Generator[None]:
    """Raises a BlockingIOError if a running ppi has locked the environment."""
    path = environment / "ppi.json"
    try:
        file = open(path, "rb")
    except FileNotFoundError:
        yield
        return
    with file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # First, so that nobody takes half of an environment for a whole one.
        path.unlink()
        yield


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
def _new_environment(
    packages: list[Package], renewed: Package | None = None, *, is_update: bool = False
) -> Generator[Path]:
    """Build and check an environment. It is deleted again if anything fails.

    It holds this same agent, so that packages cannot replace it, and all packages are
    resolved together, so that they cannot break each other. The caller switches to it,
    which no signal interrupts.
    """
    check_directories(packages)
    for package in packages:
        if package.kind == "path" and "#" in package.source:
            raise PackageError(
                f'uv cannot install from a path with a "#": {package.source}. Rename the '
                "directory."
            )
    # What SIGKILL has left behind can be the reason why the disk is full.
    _delete_unused()
    environment = Path(tempfile.mkdtemp(prefix="env-", dir=packages_folder()))
    python = str(environment / "bin" / "python")
    try:
        with _on_signals(_interrupt), tempfile.TemporaryDirectory() as folder:
            if not renewed and not is_update and _has_all(packages):
                _copy_current(environment, packages)
            else:
                venv = ["venv", "--quiet", "--relocatable", "--python", sys.executable]
                _uv(*venv, str(environment))
                resolved = Path(folder) / "requirements.txt"
                options = ["--python", python]
                # A package under development may name another place to get it from.
                options += ["--no-sources-package", "ppi-agent"]
                _check_target(options, Path(folder))
                _resolve(packages, renewed, is_update, Path(folder), resolved, options)
                _uv("pip", "sync", *options, str(resolved))
                # Before any code in there runs, because it may not be ours any more. In
                # a copy, nothing is new.
                if problem := hidden_code(environment):
                    raise PackageError(problem)
            # A package could bring files of these names, which can be links to a cache.
            (environment / "ppi.json").unlink(missing_ok=True)
            (environment / "requirements.txt").unlink(missing_ok=True)
            _save_versions(environment)
            _check(environment, packages, environment)
        # The rest takes no time, so it is too late to stop.
        with _on_signals(signal.SIG_IGN):
            yield environment
    except BaseException:
        shutil.rmtree(environment, ignore_errors=True)
        raise


def _save_versions(environment: Path) -> None:
    """Only as a wish for the next environment. The record has the commits."""
    lines = [
        f"{package.name}=={package.version}\n"
        for package in distributions(path=[str(site_of(environment))])
    ]
    path = environment / "requirements.txt"
    path.write_text("".join(sorted(lines)), encoding="utf-8")


def _check(environment: Path, packages: list[Package], folder: Path) -> None:
    """Import all packages in the environment, and write the record to `folder`."""
    python = str(environment / "bin" / "python")
    module = [python, "-I", "-m", "ppi_launcher._managed"]
    _run([*module, str(folder), json.dumps(wanted(packages))], CHECK_SECONDS)
    # The code of a package can end the check early.
    if not read_record(folder):
        raise PackageError("A package ended the process when it was imported.")


def _has_all(packages: list[Package]) -> bool:
    """Whether the current environment has them all, and this agent."""
    record = _current_record()
    agent, sources = wanted(packages)
    return (
        bool(record)
        and record["agent"] == agent
        and set(sources) <= set(record["sources"])
        and (packages_folder() / "current" / "bin" / "python").exists()
    )


def _link(source: str, target: str) -> None:
    try:
        os.link(source, target)
    except OSError:
        # Not every file system has links.
        shutil.copy2(source, target)


def _copy_current(environment: Path, packages: list[Package]) -> None:
    """Copy the current environment without what these packages do not need.

    So a package can be removed when an index or a repository cannot be reached, and the
    others stay as they are.
    """
    old = (packages_folder() / "current").resolve()
    record = read_record(old)
    assert record

    # A lock on the record is one for all its links.
    def skip_record(folder: str, _: list[str]) -> list[str]:
        return ["ppi.json"] if folder == str(old) else []

    # Installed files are replaced and not written to, so both can share them.
    shutil.copytree(
        *(old, environment),
        symlinks=True,
        ignore=skip_record,
        copy_function=_link,
        dirs_exist_ok=True,
    )
    _, sources = wanted(packages)
    listed = zip(record["sources"], record["packages"], strict=True)
    left = ["ppi-agent", *(one["name"] for source, one in listed if source in sources)]
    installed = {
        normal_name(package.name): package
        for package in distributions(path=[str(site_of(old))])
    }
    needed: set[str] = set()
    while left:
        name = normal_name(left.pop())
        if name in needed or name not in installed:
            continue
        needed.add(name)
        # Also what is only needed on other systems or for extras: it does no harm.
        for text in installed[name].requires or ():
            if match := re.match(r"[\w.-]+", text):
                left.append(match[0])
    if unneeded := sorted(installed.keys() - needed):
        # The configuration could name another place, and nothing is downloaded.
        python = str(environment / "bin" / "python")
        _uv("pip", "uninstall", "--quiet", "--no-config", "--python", python, *unneeded)
    # Two packages can have the same file, such as an empty one.
    for name in needed:
        for file in installed[name].files or ():
            path = Path(os.path.normpath(str(file.locate())))
            if path.is_relative_to(old) and path.is_file():
                copy = environment / path.relative_to(old)
                if not copy.exists():
                    copy.parent.mkdir(parents=True, exist_ok=True)
                    _link(str(path), str(copy))


def _check_target(options: list[str], folder: Path) -> None:
    """uv must not install to where its configuration says, instead of our environment."""
    shown = folder / "uv-settings"
    with shown.open("wb") as file:
        _uv("pip", "sync", *options, "--show-settings", os.devnull, output=file)
    text = shown.read_text("utf-8", errors="replace")
    if match := re.search(r"^\s*(target|prefix): Some", text, re.MULTILINE):
        raise PackageError(
            f'Your configuration of uv sets "{match[1]}" for `uv pip`, so uv would install '
            "the packages there and not in the environment of ppi. Remove it, or let the "
            "variable UV_CONFIG_FILE name a configuration for ppi without it."
        )


def _resolve(
    packages: list[Package],
    renewed: Package | None,
    is_update: bool,
    folder: Path,
    resolved: Path,
    options: list[str],
) -> None:
    """Write the exact versions of everything to the file `resolved`."""
    old = packages_folder() / "current" / "requirements.txt"
    record = _current_record()
    pins: dict[str, str] = {}
    if record and not (is_update and not renewed):
        # uv prefers the versions that it finds in the file.
        with suppress(OSError):
            shutil.copyfile(old, resolved)
        for source, installed in zip(
            record["sources"], record["packages"], strict=True
        ):
            is_renewed = renewed and is_same(parse_package(source, Path()), renewed)
            if installed["commit"] and not is_renewed:
                pins[source] = installed["commit"]
    if is_update and not renewed:
        options = [*options, "--upgrade"]
    elif renewed and renewed.kind == "pypi":
        options = [*options, "--upgrade-package", renewed.identity]
    agent = f"ppi-agent @ {_agent_wheel(folder).as_uri()}"
    wishes = folder / "packages.in"

    def compile_(packages: list[Package]) -> None:
        lines = [agent, *(_requirement(one, pins.get(one.source)) for one in packages)]
        wishes.write_text("\n".join(lines), encoding="utf-8")
        output = ["--no-header", "--no-annotate", "--output-file", str(resolved)]
        _uv("pip", "compile", *options, *output, str(wishes))

    _say("Resolving the versions of all packages together.")
    try:
        compile_(packages)
    except PackageError as error:
        if not _is_conflict(error):
            raise
        raise _explained(error, packages, compile_) from None


def _requirement(package: Package, commit: str | None) -> str:
    if package.kind == "path":
        return f"--editable {Path(package.source).as_uri()}"
    text = package.source.partition(":")[2]
    if package.kind == "pypi":
        return text
    if commit:
        # Not the @ of git@HOST.
        scheme, host, path = re.split("(?<=://)([^/]*)", text, maxsplit=1)
        text = f"{scheme}{host}{path.partition('@')[0]}@{commit}"
    return f"git+{text}"


def _is_conflict(error: PackageError) -> bool:
    # The second is about addresses, also those of what the packages need.
    texts = ("No solution found", "contain conflicting URLs")
    return any(text in str(error) for text in texts)


def _explained(
    error: PackageError,
    packages: list[Package],
    resolve: Callable[[list[Package]], None],
) -> PackageError:
    """Name only the packages that cannot be together, and what they need."""
    left = packages
    for package in packages:
        others = [one for one in left if one != package]
        try:
            resolve(others)
        except PackageError as smaller:
            if _is_conflict(smaller):
                left, error = others, smaller
    text = str(error)
    names = [package.source for package in left]
    if "ppi-agent==" in text:
        names.append(f"ppi itself (ppi-agent {version('ppi-agent')})")
    if len(names) < 2:
        return PackageError(f"{''.join(names)} cannot be installed.\n{text}")
    needs = [
        (who, what.rstrip(","))
        for who, what in re.findall(r"([\w.-]+)(?:[<>=!~]\S*)? depends? on (\S+)", text)
    ]
    # Sometimes uv lists what they need, and then its own words are clearer.
    if needs and not {"one", "both", "all"} & {what for _, what in needs}:
        lines = [f"  {who} needs {what}" for who, what in dict.fromkeys(needs)]
        text = "\n".join(lines[:10])
    listed = "\n".join(f"  {name}" for name in names)
    return PackageError(f"These cannot be installed together:\n{listed}\n{text}")


@contextmanager
def _on_signals(
    handler: Callable[[int, FrameType | None], None] | int,
) -> Generator[None]:
    # Under nohup a signal is ignored, and has to stay so.
    before = {
        number: old
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
        if (old := signal.getsignal(number)) != signal.SIG_IGN
    }
    try:
        for number in before:
            signal.signal(number, handler)
        yield
    finally:
        for number, old in before.items():
            # After an interrupt they are ignored until the process ends.
            if signal.getsignal(number) == handler:
                signal.signal(number, old)


def _interrupt(number: int, _: FrameType | None) -> None:
    # Another one would interrupt the cleanup, which always ends: what runs is killed.
    for other in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(other, signal.SIG_IGN)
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


def _uv(*arguments: str, output: IO[bytes] | int = subprocess.DEVNULL) -> None:
    # The one that ppi depends on. The PATH may have none, or an older one.
    try:
        found = [file for file in files("uv") or () if file.name == "uv"]
    except PackageNotFoundError:
        found = []
    if not found:
        raise PackageError("uv is missing. Install ppi-agent again with uv or pip.")
    _run([str(found[0].locate()), "--color", "never", *arguments], output=output)


def _run(
    command: list[str],
    seconds: float | None = None,
    output: IO[bytes] | int = subprocess.DEVNULL,
) -> None:
    """Show what the command reports, and raise with its error."""
    # Neither the current directory nor a project that these name may choose where
    # packages come from, with a uv.toml or pyproject.toml.
    projects = ("UV_PROJECT", "UV_WORKING_DIR", "UV_WORKING_DIRECTORY")
    environment = {
        name: value for name, value in os.environ.items() if name not in projects
    }
    process = subprocess.Popen(
        command,
        cwd=packages_folder(),
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=output,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        # What builds a package must not reach the terminal or ask there, and we can only
        # stop all of it as a group.
        start_new_session=True,
    )
    assert process.stderr
    problem: list[str] = []
    reader = threading.Thread(
        target=_relay, args=(process.stderr, problem), daemon=True
    )
    reader.start()
    try:
        status = process.wait(seconds)
    except subprocess.TimeoutExpired as error:
        raise PackageError(
            f"This took longer than {seconds:g} seconds, see above. Does the package wait "
            "for something when it is imported?"
        ) from error
    finally:
        # What it started can also hold the pipe open.
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        reader.join(2)
    if status:
        text = "".join(problem).strip().removeprefix("error: ")
        raise PackageError(text or f"{Path(command[0]).name} failed, see above.")


def _relay(lines: Iterable[str], problem: list[str]) -> None:
    """Show the lines, but keep the last error of uv for the message."""
    for line in lines:
        if problem or line.startswith("error: "):
            problem.append(line)
        else:
            # Even without a reader, we have to empty the pipe.
            with suppress(OSError):
                _say(line.rstrip("\n"))


def _switch(environment: Path, settings: dict[str, object] | None) -> None:
    """Use the environment and save the settings, or do neither.

    If we are killed in between, the two do not fit, and the next start repairs that.
    """
    link = packages_folder() / "current"
    before = os.readlink(link) if link.is_symlink() else None
    with _draft(settings) if settings else nullcontext() as draft:
        _point_to(environment.name)
        if draft:
            try:
                draft.replace(settings_file().resolve())
            except OSError:
                if before:
                    _point_to(before)
                else:
                    link.unlink()
                raise


@contextmanager
def _draft(settings: dict[str, object]) -> Generator[Path]:
    """The new content of the file, in a file next to it that can replace it."""
    text = json.dumps(settings, indent=2, ensure_ascii=False) + "\n"
    # Through a link, because the file may be kept somewhere else.
    path = settings_file().resolve()
    # The lock is held, so nobody else uses this name. One that a crash left is replaced.
    draft = path.with_name(".settings.json.ppi-new")
    draft.unlink(missing_ok=True)
    try:
        # It can hold API keys. If there is no file yet, only the owner can read it.
        descriptor = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with open(descriptor, "wb") as file:
            if path.exists():
                os.fchmod(descriptor, path.stat().st_mode & 0o7777)
            # Half of a surrogate pair is valid in JSON only if it is escaped.
            file.write(text.encode("utf-8", "backslashreplace"))
            file.flush()
            os.fsync(descriptor)
        yield draft
    finally:
        draft.unlink(missing_ok=True)


def _point_to(name: str) -> None:
    link = packages_folder() / "current"
    # The lock is held, so nobody else uses this name.
    draft = packages_folder() / "next"
    draft.unlink(missing_ok=True)
    draft.symlink_to(name)
    draft.replace(link)


def _say(text: str) -> None:
    print(clean(text), file=sys.stderr, flush=True)


def _tell(text: str) -> None:
    # A change must not fail because stdout cannot show a path.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")
    print(clean(text))
