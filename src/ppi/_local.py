"""Finds the extensions of a directory and the built-in ones, and imports files."""

import builtins
import hashlib
import itertools
import os
import pkgutil
import stat
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from importlib.machinery import FileFinder, ModuleSpec, PathFinder, SourceFileLoader
from importlib.metadata import EntryPoint
from importlib.util import (
    find_spec,
    module_from_spec,
    spec_from_file_location,
    spec_from_loader,
)
from pathlib import Path
from types import CodeType, ModuleType

from ppi import _builtin
from ppi._types import PpiError, SettingsError

BUILTIN = "builtin:"
"""What the names of built-in extensions begin with, as in pi."""

_PREFIX = "ppi_extension_"
_numbers = itertools.count(1)


def builtin_extension(name: str) -> EntryPoint:
    """The built-in extension with this name, such as "builtin:todo". Imports nothing."""
    names = [
        f"{BUILTIN}{module.name}"
        for module in pkgutil.iter_modules(_builtin.__path__)
        if not module.name.startswith("_")
    ]
    if name not in names:
        raise PpiError(
            f"There is no built-in extension named {name!r}. Choose from: "
            f"{', '.join(names) or '(none)'}."
        )
    module = f"{_builtin.__name__}.{name.removeprefix(BUILTIN)}"
    return EntryPoint(name, f"{module}:extension", "ppi.extensions")


def is_builtin(source: object) -> bool:
    return isinstance(source, EntryPoint) and source.module.startswith(
        f"{_builtin.__name__}."
    )


def enabled_extensions(settings: Mapping[str, object]) -> list[EntryPoint]:
    """The built-in extensions that `extensions` in the settings turns on."""
    names = settings.get("extensions", [])
    if not isinstance(names, list):
        raise SettingsError(
            f'"extensions" must be a list, such as ["{BUILTIN}NAME"], not {names!r}'
        )
    for name in names:
        if not isinstance(name, str) or not name.startswith(BUILTIN):
            raise SettingsError(
                f'"extensions" turns on built-in extensions, as "{BUILTIN}NAME", and not '
                f"{name!r}. Put your own into the directory `extensions` next to the "
                "settings file."
            )
    return [builtin_extension(name) for name in names]


def find_extensions(folder: Path) -> list[Path]:
    """As in pi, the files in it, and its directories that are Python packages.

    What begins with a dot or an underscore is not one, so that files can share a module.
    """
    try:
        entries = sorted(folder.iterdir())
        found = []
        for path in entries:
            if not path.name.startswith((".", "_")) and (file := _entry_file(path)):
                found.append(file)
    except (FileNotFoundError, NotADirectoryError) as error:
        for link in (folder.parent, folder):
            if link.is_symlink() and not link.exists():
                raise PpiError(
                    f"The extensions in {folder} cannot be loaded, because {link} is a "
                    "link to nowhere. Repair or remove it."
                ) from error
        return []
    except OSError as error:
        raise PpiError(
            f"Could not look for extensions in {error.filename or folder}: "
            f"{error.strerror}. Repair or remove it."
        ) from error
    return found


def _entry_file(path: Path) -> Path | None:
    """The file to load, or None if it is no extension.

    A link to nowhere counts as one, which then does not load: it may be a gate.
    """
    package = path / "__init__.py"
    # Not `exists()`, which can hide that a directory is not readable.
    with suppress(FileNotFoundError, NotADirectoryError):
        os.lstat(package)
        return package
    try:
        is_folder = stat.S_ISDIR(os.stat(path).st_mode)
    except FileNotFoundError:
        return path
    return path if path.suffix == ".py" and not is_folder else None


@dataclass(frozen=True)
class ExtensionCode:
    """What an extension from a file consisted of when a session loaded it.

    A child session runs this again, and not what is on disk by then: the model can
    change files, and a permission gate must not become weaker by that. What is imported
    later is added, because the session itself runs that too.
    """

    path: Path
    """Where its main file really is, without links."""
    codes: dict[str, CodeType] = field(default_factory=dict)
    """By the name of the helper module. That of the main file is empty."""
    specs: dict[str, ModuleSpec | None] = field(default_factory=dict)
    """Where each helper module was found, or None for one that did not exist."""
    own: dict[str, bool] = field(default_factory=dict)
    """Whether a name that it imports is a helper module and not a library."""
    hashes: dict[Path, str | None] = field(default_factory=dict)
    """The SHA-256 of what ran. For a directory, also of its other Python files."""


@dataclass(frozen=True)
class ExtensionFile:
    name: str
    """As the user gave it, which errors then show."""
    path: Path
    """Absolute, because the directory of the process can change."""
    code: ExtensionCode | None = None
    """What to run instead of the file."""


@dataclass
class Imported:
    """An extension from a file as one session runs it."""

    file: ExtensionFile
    """With its code, for a child session."""
    code: ExtensionCode
    module: ModuleType
    is_again: bool
    refused: PpiError | None = None
    """Why a helper module was not imported. The extension may have hidden that."""

    def refuse(self, name: str) -> PpiError:
        # Not an ImportError, which a gate may take for "there are no rules".
        self.refused = PpiError(
            f'The extension "{self.file.name}" imports its module {name!r}, but its '
            "parent session has not loaded that from a .py file. A child session runs only "
            "code that its parent has loaded, because files can have changed since. Import "
            "it at the top of the extension, and then /reload."
        )
        return self.refused


_imported: dict[str, Imported] = {}
"""By the name of the module."""


def import_file(file: ExtensionFile) -> Imported:
    """Import the file, or the package in the directory, as a new module.

    Its own helper modules become submodules of it, so no other extension and no other
    library ever sees them.
    """
    if not file.code and file.path.is_dir():
        name = os.path.join(file.name, "__init__.py")
        file = replace(file, name=name, path=file.path / "__init__.py")
    if _Finder not in sys.meta_path:
        sys.meta_path.insert(0, _Finder)
    root = f"{_PREFIX}{next(_numbers)}"
    if not (code := file.code):
        # As Python does for a script: a link leads to where its helpers are.
        code = ExtensionCode(Path(os.path.realpath(file.path)))
        data = file.path.read_bytes()
        code.hashes[code.path] = hashlib.sha256(data).hexdigest()
        # Under the name that the user gave, which errors then show.
        code.codes[""] = compile(data, file.name, "exec", dont_inherit=True)
    loader = _Loader(root, str(file.path))
    spec = spec_from_loader(root, loader, is_package=True)
    assert spec
    spec.submodule_search_locations = [str(code.path.parent)]
    module = module_from_spec(spec)
    imported = Imported(replace(file, code=code), code, module, bool(file.code))
    # Dataclasses, among others, look up their module there.
    sys.modules[root] = module
    _imported[root] = imported
    try:
        _run(code.codes[""], module, imported)
    except BaseException:
        forget(root)
        raise
    if not imported.is_again and file.path.name == "__init__.py":
        for other in python_files(code.path.parent):
            if other not in code.hashes:
                code.hashes[other] = file_hash(other)
    return imported


def forget(root: str) -> None:
    """Drop the module and its helpers. Code of them that still runs keeps what it has."""
    _imported.pop(root, None)
    for name in list(sys.modules):
        if name == root or name.startswith(f"{root}."):
            del sys.modules[name]


def python_files(folder: Path) -> list[Path]:
    # A folder can have such a name, and a link lead nowhere.
    return [file for file in folder.rglob("*.py") if file.is_file()]


def file_hash(file: Path) -> str | None:
    try:
        return hashlib.sha256(file.read_bytes()).hexdigest()
    except OSError:
        return None


class _Loader(SourceFileLoader):
    """Compiles the source each time, or runs what the parent session has compiled.

    A `__pycache__` next to it can be outdated, or hold other code than the user has read.
    """

    def exec_module(self, module: ModuleType) -> None:
        root, _, name = module.__name__.partition(".")
        imported = _imported[root]
        code = imported.code
        if not imported.is_again:
            path = self.get_filename(module.__name__)
            data = self.get_data(path)
            code.hashes[Path(path)] = hashlib.sha256(data).hexdigest()
            code.codes[name] = self.source_to_code(data, path)
        elif name not in code.codes:
            raise imported.refuse(name)
        _run(code.codes[name], module, imported)


class _Finder:
    """Finds the helper modules of extensions, and nothing else."""

    @staticmethod
    def find_spec(
        name: str, path: Sequence[str] | None, target: ModuleType | None = None
    ) -> ModuleSpec | None:
        root, _, helper = name.partition(".")
        if not path or not (imported := _imported.get(root)):
            return None
        specs = imported.code.specs
        if not imported.is_again:
            # A new one each time, because it remembers what a directory holds.
            found = (
                FileFinder(folder, (_Loader, [".py"])).find_spec(name)
                for folder in path
            )
            spec = next(filter(None, found), None)
            if spec or not PathFinder.find_spec(name, path):
                specs[helper] = spec
            # Otherwise it is a compiled module, which Python loads and we cannot keep.
            return spec
        if helper not in specs:
            raise imported.refuse(helper)
        if not (known := specs[helper]):
            # With None, Python would look for it by itself.
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        folders = known.submodule_search_locations
        if not known.origin:
            # A directory without an `__init__.py`.
            spec = ModuleSpec(name, None, is_package=True)
            spec.submodule_search_locations = folders
            return spec
        return spec_from_file_location(
            name,
            known.origin,
            loader=_Loader(name, known.origin),
            submodule_search_locations=folders,
        )


def _run(code: CodeType, module: ModuleType, imported: Imported) -> None:
    vars(module)["__builtins__"] = vars(builtins) | {"__import__": _importer(imported)}
    exec(code, vars(module))


def _importer(imported: Imported) -> Callable[..., ModuleType]:
    """The `import` of an extension, which also finds the modules next to its file.

    With `sys.path`, everything else would find them too, and two extensions could not
    both have a `helper`. Installed libraries win, as for a package: the directory can be
    a project that is not trusted, with a `json.py` in it.
    """

    root, own = imported.module.__name__, imported.code.own
    folder = imported.code.path.parent

    def is_own(name: str) -> bool:
        if imported.is_again and name in own:
            return own[name]
        is_library = name in sys.modules or find_spec(name) is not None
        if imported.is_again:
            if not is_library:
                # Also if there is no such file: it can have been deleted since.
                raise imported.refuse(name)
            return False
        is_here = (folder / f"{name}.py").is_file() or (folder / name).is_dir()
        own[name] = is_here and not is_library
        return own[name]

    def import_(
        name: str,
        globals: Mapping[str, object] | None = None,
        locals: Mapping[str, object] | None = None,
        fromlist: Sequence[str] | None = (),
        level: int = 0,
    ) -> ModuleType:
        top = name.partition(".")[0]
        if level or not is_own(top):
            return __import__(name, globals, locals, fromlist or (), level)
        module = __import__(f"{root}.{name}", globals, locals, fromlist or ())
        return module if fromlist else sys.modules[f"{root}.{top}"]

    return import_
