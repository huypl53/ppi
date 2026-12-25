"""Wheels for tests that install without network, made from what is installed already."""

import base64
import hashlib
import re
from collections.abc import Iterator, Mapping
from importlib.metadata import Distribution, PackageNotFoundError, distribution
from importlib.util import cache_from_source
from pathlib import Path
from py_compile import PycInvalidationMode, compile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

SOURCES = Path(__file__).parent.parent / "src"


def write_wheel(folder: Path, name: str, tag: str, files: Mapping[str, bytes]) -> Path:
    """`name` is the name and the version, as in `my_package-1.0`."""
    path = folder / f"{name}-{tag}.whl"
    with ZipFile(path, "w") as wheel:
        for file, data in files.items():
            wheel.writestr(file, data)
        record = "".join(
            f"{file},sha256={_hash(data)},{len(data)}\n" for file, data in files.items()
        )
        wheel.writestr(f"{name}.dist-info/RECORD", record)
    return path


def _hash(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return base64.urlsafe_b64encode(digest).decode().rstrip("=")


def simple_wheel(
    folder: Path,
    name: str,
    version: str,
    code: str,
    entry_points: str = "",
    needs: str = "",
) -> Path:
    info = f"{name}-{version}.dist-info"
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    metadata += f"Requires-Dist: {needs}\n" if needs else ""
    wheel = "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    files = {
        f"{name}.py": code,
        f"{info}/METADATA": metadata,
        f"{info}/WHEEL": wheel,
        f"{info}/entry_points.txt": entry_points,
    }
    data = {file: text.encode() for file, text in files.items()}
    return write_wheel(folder, f"{name}-{version}", "py3-none-any", data)


def put_package(
    folder: Path, name: str, files: Mapping[str, str], entries: str
) -> Path:
    """Put it into a directory for `sys.path`, as an installation does."""
    info = f"{name.replace('-', '_')}-1.0.dist-info"
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n"
    declared = {f"{info}/METADATA": metadata, f"{info}/entry_points.txt": entries}
    for file, text in {**files, **declared}.items():
        path = folder / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return folder


def dependency_wheels(folder: Path) -> None:
    """The dependencies of ppi, for the Python that runs the tests."""
    for dist in _dependencies("ppi-agent", set()):
        wheel_again(folder, dist, compiled=True)


def wheel_again(folder: Path, dist: Distribution, *, compiled: bool = False) -> None:
    """The wheel that this was installed from.

    With `compiled`, Python does not compile it again in every new environment.
    """
    info = _info(dist)
    name = info.removesuffix(".dist-info")
    generated = {script.name for script in dist.entry_points}
    files = {}
    for file in dist.files or ():
        if ".." not in file.parts:
            target = str(file)
        elif file.name not in generated:
            target = f"{name}.data/scripts/{file.name}"
        else:
            continue
        if _is_part(target):
            source = Path(str(file.locate()))
            files[target] = source.read_bytes()
            if compiled and source.suffix == ".py":
                files[cache_from_source(target)] = _compiled(source, target)
    tag = re.search(r"^Tag: (.+)$", files[f"{info}/WHEEL"].decode(), re.MULTILINE)
    assert tag
    write_wheel(folder, name, tag[1], files)


def _compiled(source: Path, name: str) -> bytes:
    with TemporaryDirectory() as folder:
        # Valid whatever time the installation gives to the source.
        mode = PycInvalidationMode.UNCHECKED_HASH
        path = compile(str(source), f"{folder}/pyc", name, True, invalidation_mode=mode)
        assert path
        return Path(path).read_bytes()


def agent_wheel(folder: Path, version: str, needs: str = "") -> Path:
    """What a user of `ppi` installs, unlike the checkout that the tests run in."""
    dist = distribution("ppi-agent")
    old = _info(dist)
    new = f"ppi_agent-{version}.dist-info"
    files = {
        str(file.relative_to(SOURCES)): file.read_bytes()
        for file in SOURCES.glob("ppi*/**/*")
        if file.is_file() and _is_part(str(file))
    }
    for name in ("METADATA", "WHEEL", "entry_points.txt"):
        text = dist.read_text(name)
        assert text, f"{old} has no {name}"
        about = f"Version: {version}" + (f"\nRequires-Dist: {needs}" if needs else "")
        text = re.sub(r"(?m)^Version: .+$", about, text)
        files[f"{new}/{name}"] = text.encode()
    return write_wheel(folder, f"ppi_agent-{version}", "py3-none-any", files)


def _dependencies(name: str, seen: set[str]) -> Iterator[Distribution]:
    for requirement in distribution(name).requires or ():
        match = re.match(r"[\w.-]+", requirement)
        assert match
        if match[0] in seen or "extra ==" in requirement:
            continue
        seen.add(match[0])
        try:
            dist = distribution(match[0])
        except PackageNotFoundError:
            continue  # Only needed on another platform.
        yield dist
        yield from _dependencies(match[0], seen)


def _info(dist: Distribution) -> str:
    return next(
        file.parts[0]
        for file in dist.files or ()
        if file.parts[0].endswith(".dist-info")
    )


def _is_part(file: str) -> bool:
    return not file.endswith(
        (".pyc", "/RECORD", "/INSTALLER", "/REQUESTED", "/direct_url.json")
    )
