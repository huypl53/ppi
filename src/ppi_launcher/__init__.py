"""The `ppi` command. It runs the agent in the environment that has the user's packages.

It imports only the standard library, and `ppi` itself only if there is no package. The
libraries that it finds here can be of other versions than those in that environment.
"""

import fcntl
import json
import os
import re
import shlex
import signal
import sys
from contextlib import nullcontext, suppress
from importlib.metadata import PackagePath, files
from pathlib import Path
from typing import Literal, NamedTuple, TypedDict


class PackageError(Exception):
    """What is wrong with the packages, and how to fix it."""


def main() -> int:
    try:
        if sys.argv[1:2] and sys.argv[1] in ("install", "list", "update", "remove"):
            from ppi_launcher._install import manage

            return manage(sys.argv[1], sys.argv[2:])
        # Packages must not break these. As the only argument they cannot be a prompt or
        # the value of an option.
        is_help = sys.argv[1:] in (["--help"], ["-h"])
        packages = []
        if sys.argv[1:] != ["--version"]:
            with suppress(PackageError) if is_help else nullcontext():
                packages = _configured_packages()
        # The help lists the flags of packages, but does not install any for that.
        environment = _environment(packages, may_build=not is_help)
        if environment:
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
        print(clean(str(error)), file=sys.stderr)
        return 1
    from ppi.cli import main as run_agent

    return run_agent()


def clean(text: str) -> str:
    """Without what could control the terminal, and without the credentials of URLs.

    The user name for SSH is not secret, and the address does not work without it.
    """
    text = "".join(c if c.isprintable() or c in "\n\t" else "?" for c in text)
    text = re.sub(
        r"(ssh://[^/\s:@]+@)|(?<=://)[^/\s]*@", lambda match: match[1] or "***@", text
    )
    return re.sub(r"(https?://[^\s?`]*\?)[^\s`]+", r"\1***", text)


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


class Package(NamedTuple):
    """An entry of `packages` in the settings."""

    kind: Literal["path", "pypi", "git"]
    source: str
    """As the user can write it anywhere: a path is absolute."""
    identity: str
    """What is the same in two versions: the path, the name, or the address."""


class Installed(TypedDict):
    """A package as an environment has it."""

    name: str
    version: str
    commit: str | None
    provides: list[str]


class Record(TypedDict):
    """What an environment was made for, and what it has."""

    agent: list[list[str | None]]
    sources: list[str]
    packages: list[Installed]


_PYPI = re.compile(
    r"(?P<name>[A-Za-z0-9](?:[\w.-]*[A-Za-z0-9])?)"
    r"(?:(?:==|!=|~=|<=|>=|<|>)[\w.*+!-]+(?:,(?!$)|$))*",
    re.ASCII,
)
_GIT = re.compile(
    r"(?:(?:https?://|ssh://(?:[\w.-]+@)?)(?P<host>[A-Za-z0-9][\w.-]*(?::\d+)?)|file://)"
    r"(?P<path>/[^\s@#?$;\\{}]+)(?:@[\w.+][\w.+/-]*)?",
    re.ASCII,
)


def parse_package(text: str, folder: Path) -> Package:
    """`folder` is where a relative path starts."""
    prefix, _, rest = text.partition(":")
    if prefix == "pypi":
        if not (match := _PYPI.fullmatch(rest)):
            raise PackageError(
                f"{text!r} is not a package on PyPI. Write it as pypi:NAME or "
                "pypi:NAME==VERSION."
            )
        return Package("pypi", f"pypi:{rest}", normal_name(match["name"]))
    if prefix == "git":
        # As in pi, the address of a web page of a repository without its scheme.
        url = rest if "://" in rest else f"https://{rest}"
        if not (match := _GIT.fullmatch(url)):
            # The address is not shown, because it may hold a password.
            raise PackageError(
                "The address of a git package cannot be used. Write it as "
                "git:https://HOST/PATH, git:ssh://git@HOST/PATH or git:file:///PATH, "
                "with @TAG, @BRANCH or @COMMIT at the end if you want a certain one. It "
                "must not hold a user name with a password or token, because the settings "
                "file is no place for them: use a credential helper of git, or SSH."
            )
        path = match["path"].rstrip("/").removesuffix(".git")
        return Package("git", f"git:{url}", (match["host"] or "").lower() + path)
    if "://" in text:
        # Not shown either.
        raise PackageError(
            "An address is not enough to tell where a package comes from. Write git: "
            "before that of a git repository, as in git:https://HOST/PATH."
        )
    path = os.path.normpath(folder / os.path.expanduser(text))
    return Package("path", path, path)


def normal_name(name: str) -> str:
    """The spelling in which all names of one distribution are equal."""
    return re.sub(r"[-_.]+", "-", name).lower()


def package_entries(settings: dict[str, object]) -> list[str]:
    """The packages as they are written in the settings."""
    entries = settings.get("packages", [])
    if isinstance(entries, list):
        texts = [entry for entry in entries if isinstance(entry, str) and entry]
        if len(texts) == len(entries):
            return texts
    raise PackageError(
        f'Could not use {settings_file()}: "packages" must be a list of texts.'
    )


def package_of(entry: str) -> Package:
    """As in pi, a relative path starts at the directory of the settings file."""
    try:
        return parse_package(entry, settings_file().parent)
    except PackageError as error:
        raise PackageError(
            f'Could not use "packages" in {settings_file()}: {error}'
        ) from error


def packages_of(entries: list[str]) -> list[Package]:
    """Each package once, however often it is listed."""
    packages: list[Package] = []
    for package in map(package_of, entries):
        if not any(is_same(package, other) for other in packages):
            packages.append(package)
    return packages


def is_same(package: Package, other: Package) -> bool:
    if package.kind != other.kind:
        return False
    if package.identity == other.identity:
        return True
    return package.kind == "path" and is_same_file(package.source, other.source)


def is_same_file(path: str, other: str) -> bool:
    """Also through a link, or in another case on a disk that ignores it."""
    try:
        return os.path.samefile(path, other)
    except OSError:
        return False


def _configured_packages() -> list[Package]:
    try:
        settings = read_settings()
    except PackageError:
        # The agent says so itself when it needs them, and `--help` works without.
        return []
    packages = packages_of(package_entries(settings))
    check_directories(packages)
    return packages


def check_directories(packages: list[Package]) -> None:
    for package in packages:
        if package.kind == "path" and not os.path.isdir(package.source):
            raise PackageError(
                f"The directory of the package {package.source} is gone. Put it back, or "
                f"remove the package with: {removal(package)}"
            )


def removal(package: Package) -> str:
    """The command that the user can copy."""
    return f"ppi remove {shlex.quote(package.source)}"


def _environment(packages: list[Package], *, may_build: bool) -> Path | None:
    """The environment to run in, which nobody deletes while we do."""
    while packages:
        environment = current_environment(packages)
        if not environment and may_build:
            from ppi_launcher._install import renew_environment

            environment = renew_environment()
        if not environment or _hold(environment):
            return environment
        # Another process has replaced and deleted it just now.
    return None


def _hold(environment: Path) -> bool:
    """Lock it for as long as this process runs, also after it became the agent."""
    try:
        descriptor = os.open(environment / "ppi.json", os.O_RDONLY)
    except FileNotFoundError:
        return False
    fcntl.flock(descriptor, fcntl.LOCK_SH)
    os.set_inheritable(descriptor, True)
    # It can have been deleted while we waited.
    return os.fstat(descriptor).st_nlink > 0


def current_environment(packages: list[Package]) -> Path | None:
    """The environment in use, unless it was made for other packages or another agent."""
    try:
        # Not the link itself, so that a running agent keeps the environment it has.
        environment = packages_folder() / os.readlink(packages_folder() / "current")
    except OSError:
        return None
    return environment if fits(environment, packages) else None


def fits(environment: Path, packages: list[Package]) -> bool:
    # Its Python is a link, which breaks when that version of Python is uninstalled.
    if not (environment / "bin" / "python").exists():
        return False
    agent, sources = wanted(packages)
    record = read_record(environment)
    return bool(record) and (record["agent"], record["sources"]) == (agent, sources)


def read_record(environment: Path) -> Record | None:
    """None if the environment is not finished."""
    try:
        text = (environment / "ppi.json").read_text(encoding="utf-8")
        record: Record = json.loads(text)
    except (OSError, ValueError):
        return None
    # An older ppi wrote other fields.
    return record if Record.__required_keys__ <= record.keys() else None


def wanted(packages: list[Package]) -> tuple[list[list[str | None]], list[str]]:
    """What an environment is made for: the agent, by its files, and the sources."""
    agent: list[list[str | None]] = [
        [str(file), file.hash.value if file.hash else None] for file in agent_files()
    ]
    return agent, [package.source for package in packages]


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
