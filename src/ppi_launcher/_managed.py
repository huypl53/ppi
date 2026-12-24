"""Finds the extensions of the packages, inside of the environment that has them."""

import json
import os
import signal
import sys
import traceback
from importlib.metadata import Distribution, EntryPoint, distribution, distributions
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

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

    found: dict[str, Distribution] = {}
    for package in distributions():
        if text := package.read_text("direct_url.json"):
            url = urlsplit(json.loads(text)["url"])
            found[os.path.realpath(url2pathname(url.path))] = package
    packages, extensions = [], {}
    for path in paths:
        package = found[os.path.realpath(path)]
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
                frame = traceback.extract_tb(error.__traceback__)[-1]
                return (
                    f"{what} cannot be imported: {type(error).__name__}: {error} "
                    f"({frame.filename}, line {frame.lineno})"
                )
            if not callable(function):
                return (
                    f"{what} is not a function. In its pyproject.toml, name the "
                    'function that takes the ExtensionAPI, as in "my_module:extension".'
                )
    record = {**record, "packages": packages, "extensions": extensions}
    _RECORD.write_text(json.dumps(record), encoding="utf-8")
    return None


if __name__ == "__main__":
    # Ctrl-C also reaches us, and ppi says what there is to say.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    wanted = json.loads(sys.argv[1])
    sys.exit(_check(wanted, wanted["paths"]))
