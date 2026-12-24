"""Finds the extensions of the packages, inside of the environment that has them."""

import importlib
import json
import os
import signal
import sys
import traceback
from importlib.metadata import Distribution, EntryPoint, distribution, distributions
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

from ppi_launcher import is_same

_RECORD = Path(sys.prefix, "ppi.json")


def package_extensions() -> list[EntryPoint]:
    """The extensions of the installed packages, in the order of the settings.

    There are none outside of the managed environment, which may be that of a project.
    Those of a dependency do not count, because the user did not choose it.
    """
    try:
        record = json.loads(_RECORD.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    return [
        extension
        for name in record["packages"]
        for extension in _extensions(distribution(name))
    ]


def _extensions(package: Distribution) -> list[EntryPoint]:
    return list(package.entry_points.select(group="ppi.extensions"))


def _check(record: dict[str, object], paths: list[str]) -> str | None:
    """Write the record if the agent and all extensions can be imported.

    Otherwise return what is wrong. The extensions are not started.
    """
    import ppi.cli  # noqa: F401

    found: list[tuple[Path, Distribution]] = []
    for package in distributions():
        if text := package.read_text("direct_url.json"):
            url = urlsplit(json.loads(text)["url"])
            found.append((Path(url2pathname(url.path)), package))
    packages, extensions = [], {}
    for path in paths:
        package = next(item for place, item in found if is_same(place, Path(path)))
        packages.append(package.name)
        extensions[path] = [extension.name for extension in _extensions(package)]
        if not extensions[path]:
            return (
                f"{path} has no extension. Declare one in its pyproject.toml, such as:\n"
                '[project.entry-points."ppi.extensions"]\n'
                'my-extension = "my_module:extension"'
            )
        for extension in _extensions(package):
            what = f'The extension "{extension.name}" of {path}'
            try:
                function = extension.load()
            except (Exception, SystemExit) as error:  # noqa: BLE001, it can be anything
                return (
                    f"{what} cannot be imported: {type(error).__name__}: {error}"
                    f"{_place(error, path)}"
                )
            if not callable(function):
                return (
                    f"{what} is not a function. In its pyproject.toml, name the "
                    'function that takes the ExtensionAPI, as in "my_module:extension".'
                )
    record = {**record, "packages": packages, "extensions": extensions}
    _RECORD.write_text(json.dumps(record), encoding="utf-8")
    return None


def _place(error: BaseException, path: str) -> str:
    """Where to look for the cause."""
    ours = (__file__, os.path.dirname(importlib.__file__), "<frozen importlib")
    for frame in reversed(traceback.extract_tb(error.__traceback__)):
        if not frame.filename.startswith(ours):
            return f" ({frame.filename}, line {frame.lineno})"
    if isinstance(error, ImportError | AttributeError):
        # None of the package's code ran, so what the entry point names does not exist.
        return f". Check the entry point in {path}/pyproject.toml."
    return ""


if __name__ == "__main__":
    # Ctrl-C also reaches us, and ppi says what there is to say.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    wanted = json.loads(sys.argv[1])
    sys.exit(_check(wanted, wanted["paths"]))
