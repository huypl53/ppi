"""Finds the extensions of a directory and the built-in ones, and imports files."""

import builtins
import itertools
import os
import pkgutil
import stat
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from importlib.machinery import FileFinder, ModuleSpec, SourceFileLoader
from importlib.metadata import EntryPoint
from importlib.util import find_spec, module_from_spec, spec_from_loader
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


def import_file(name: str) -> tuple[str, ModuleType]:
    """Import the file, or the package in the directory, as a new module.

    Returns the name of the file and the module. Its own helper modules become submodules
    of it, so no other extension and no other library ever sees them.
    """
    path = Path(name).expanduser()
    if path.is_dir():
        name, path = os.path.join(name, "__init__.py"), path / "__init__.py"
    if _Finder not in sys.meta_path:
        sys.meta_path.insert(0, _Finder)
    root = f"{_PREFIX}{next(_numbers)}"
    # As Python does for a script: a link leads to where its helpers are.
    folder = Path(os.path.realpath(path)).parent
    loader = _Loader(root, str(path.absolute()))
    spec = spec_from_loader(root, loader, is_package=True)
    assert spec
    spec.submodule_search_locations = [str(folder)]
    module = module_from_spec(spec)
    # Under the name that the user gave, which errors then show.
    code = compile(path.read_bytes(), name, "exec", dont_inherit=True)
    # Dataclasses, among others, look up their module there.
    sys.modules[root] = module
    try:
        _run(code, module, root, folder)
    except BaseException:
        forget(root)
        raise
    return name, module


def forget(root: str) -> None:
    """Drop the module and its helpers. Code of them that still runs keeps what it has."""
    for name in list(sys.modules):
        if name == root or name.startswith(f"{root}."):
            del sys.modules[name]


class _Loader(SourceFileLoader):
    """Compiles the source each time.

    A `__pycache__` next to it can be outdated, or hold other code than the user has read.
    """

    def get_code(self, fullname: str) -> CodeType:
        path = self.get_filename(fullname)
        return self.source_to_code(self.get_data(path), path)

    def exec_module(self, module: ModuleType) -> None:
        root = module.__name__.partition(".")[0]
        folder = Path(sys.modules[root].__path__[0])
        _run(self.get_code(module.__name__), module, root, folder)


class _Finder:
    """Finds the helper modules of extensions, and nothing else."""

    @staticmethod
    def find_spec(
        name: str, path: Sequence[str] | None, target: ModuleType | None = None
    ) -> ModuleSpec | None:
        if not path or not name.startswith(_PREFIX):
            return None
        # A new one each time, because it remembers what a directory holds.
        found = (
            FileFinder(folder, (_Loader, [".py"])).find_spec(name) for folder in path
        )
        return next(filter(None, found), None)


def _run(code: CodeType, module: ModuleType, root: str, folder: Path) -> None:
    vars(module)["__builtins__"] = vars(builtins) | {
        "__import__": _importer(root, folder)
    }
    exec(code, vars(module))


def _importer(root: str, folder: Path) -> Callable[..., ModuleType]:
    """The `import` of an extension, which also finds the modules next to its file.

    With `sys.path`, everything else would find them too, and two extensions could not
    both have a `helper`. Installed libraries win, as for a package: the directory can be
    a project that is not trusted, with a `json.py` in it.
    """

    def is_own(name: str) -> bool:
        if not ((folder / f"{name}.py").is_file() or (folder / name).is_dir()):
            return False
        return name not in sys.modules and find_spec(name) is None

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
