"""Session files in pi's JSONL format, version 3, as pi 1.11.0 writes them."""

import fcntl
import json
import math
import os
import re
import stat
import tempfile
import uuid
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import takewhile
from pathlib import Path
from typing import Any, NoReturn

from ppi._types import PpiError, SessionFileError

type Entry = dict[str, object]


@dataclass(frozen=True)
class SessionInfo:
    """What a list of sessions shows about one of them."""

    path: Path
    id: str
    cwd: str
    """The directory it works in, also when it is resumed from another one."""
    name: str | None
    modified: datetime
    user_messages: dict[str, str]
    """The text of the user's messages, by entry ID. `fork_session` takes such an ID.

    They are of all branches, so not all of them need to be part of the conversation
    that goes on.
    """
    extensions: dict[str, str]
    """For those of `user_messages` that an extension sent: which one, by entry ID."""


def list_sessions(cwd: str | os.PathLike[str] | None = None) -> Iterator[SessionInfo]:
    """The saved sessions of the current directory, or of `cwd`, latest first.

    Each file is read when it is its turn. One that is not a session is left out.
    """
    cwd = current_directory() if cwd is None else _normalized(os.fspath(cwd))
    for path in _files(cwd):
        try:
            info = session_info(path)
        except SessionFileError:
            continue
        # Different directories can share a folder: pi's name for it is not unique.
        if info.cwd == cwd:
            yield info


def latest_session() -> SessionInfo | None:
    """The first of `list_sessions`, but one that cannot be read is an error.

    Otherwise an older conversation would go on, and nobody would know.
    """
    cwd = current_directory()
    for path in _files(cwd):
        try:
            info = session_info(path)
        except SessionFileError as error:
            raise SessionFileError(
                f"The latest session of this directory cannot be used. {error} Move "
                "the file away, or choose another session: use --resume, or "
                "list_sessions() in the SDK."
            ) from error
        if info.cwd == cwd:
            return info
    return None


def _files(cwd: str) -> list[Path]:
    """What can be a session of the directory, latest first."""
    found: list[tuple[int, Path]] = []
    for path in _folder(cwd).glob("*.jsonl"):
        try:
            status = path.stat()
        except OSError:
            continue
        # Reading a pipe would wait forever. An empty file is all that is left if ppi
        # is killed while it creates one.
        if stat.S_ISREG(status.st_mode) and status.st_size:
            found.append((status.st_mtime_ns, path))
    return [path for _, path in sorted(found, reverse=True)]


def session_info(path: str | os.PathLike[str]) -> SessionInfo:
    """Read the name, the user's messages and so on of a session of ppi or pi."""
    # shortcut: reads the whole file for a few fields, keep an index of them when
    # listing many long sessions gets slow.
    path = Path(path).absolute()
    stored = _read(path)
    # A newer version is an error only when the session is used, so that the latest one
    # is never passed over for an older one.
    if stored.version in (1, 2):
        _migrate(stored)
    entries = stored.entries()
    return SessionInfo(
        path=path,
        id=str(stored.header["id"]),
        cwd=_normalized(str(stored.header.get("cwd", ""))),
        name=session_name(entries),
        modified=datetime.fromtimestamp(stored.modified, UTC),
        user_messages={
            str(entry["id"]): text
            for entry in entries
            if _is_user_message(entry) and (text := _message_text(entry))
        },
        extensions=senders(entries),
    )


def fork_session(source: str | os.PathLike[str], entry_id: str | None = None) -> Path:
    """Copy a session, whole or up to a message of the user, and return the new file.

    As in pi, the message itself is left out, so that another one can take its place.
    The copy belongs to the current directory and names its parent. The source, which
    may also be a session of pi, is not changed. `session_info` lists its messages.
    """
    source = Path(source).absolute()
    stored = _read(source)
    _migrate(stored)
    # The entries stay as they are, with their IDs and with fields ppi does not know.
    if entry_id is None:
        stored.branch(stored.leaf())
        stored.lines = [
            (line, entry)
            for line, entry in stored.lines
            if not (entry and entry.get("type") == "session")
        ]
        kept = stored.data() if stored.lines else b""
    else:
        by_id = stored.by_id()
        if entry_id not in by_id or not _is_user_message(by_id[entry_id][1]):
            raise SessionFileError(
                f"{source} has no user message with the ID {entry_id!r}. "
                "session_info() lists them."
            )
        kept = b"".join(line + b"\n" for line, _ in stored.branch(entry_id)[:-1])
    path, header = _new_session(current_directory(), parentSession=str(source))
    return _create(path, header + kept)


def import_session(source: str | os.PathLike[str]) -> Path:
    """Copy a session of pi to ppi's own directory, and return the new file.

    Older versions of the format are converted in the copy. The source is only read.
    """
    source = Path(source).absolute()
    stored = _read(source)
    _migrate(stored)
    # Now, so that no copy is left behind that cannot be opened.
    stored.branch(stored.leaf())
    folder = _folder(_directory(stored))
    return _create(folder / f"{source.stem}.jsonl", stored.data())


class SessionFile:
    """Appends entries to one file, which is created by the first saved entry.

    From then on it is locked until `close()`. Without `persist` there is never a file,
    and the entries are only kept here.
    """

    def __init__(
        self, header: Entry, path: Path, cwd: str, *, persist: bool = True
    ) -> None:
        self.header = header
        self.id = str(header["id"])
        self.path = path
        self.cwd = cwd
        self.persist = persist
        self.name: str | None = None
        self.branch: list[Entry] = []
        """The entries that lead to the last one, also those that are not saved yet."""
        self.lost_lines = 0
        self._descriptor: int | None = None
        self._size = 0
        self._ids: set[str] = set()
        self._leaf: str | None = None
        self._unsaved = b""
        self._has_own_folder = False

    @classmethod
    def new(
        cls,
        cwd: str,
        *,
        persist: bool = True,
        folder: Path | None = None,
        **fields: object,
    ) -> "SessionFile":
        """`folder` is another place than the usual one, and is created with its parents.

        The header gets the fields.
        """
        path, header = _new_session(cwd, **fields)
        if folder:
            path = Path(cwd, folder.expanduser(), path.name)
        file = cls(json.loads(header), path, cwd, persist=persist)
        file._has_own_folder = bool(folder)
        file._unsaved = header
        return file

    @classmethod
    def open(cls, path: str | os.PathLike[str]) -> tuple["SessionFile", list[Entry]]:
        """Continue a session. Nothing is written until an entry is appended.

        Also returns all its entries, with those of other branches.
        """
        try:
            path = Path(path).resolve(strict=True)
        except (OSError, ValueError) as error:
            _cannot_read(Path(path), error)
        own = _sessions().resolve()
        if not path.is_relative_to(own):
            raise SessionFileError(
                f"{path} is not in {own}, and ppi writes nowhere else. Import it, and "
                "continue the copy."
            )
        try:
            descriptor = os.open(path, os.O_RDWR | os.O_APPEND)
        except OSError as error:
            _cannot_read(path, error)
        try:
            # Before reading, so that nothing can be added in between.
            _lock(descriptor, path)
            stored = _read(path)
            if stored.version != 3:
                stored.check_version()
                raise SessionFileError(
                    f"{path} has version {stored.version} of the format, and ppi never "
                    "rewrites a session. Import it, and continue the copy."
                )
            file = cls(stored.header, path, _directory(stored))
            file._ids = set(stored.by_id())
            file._leaf = stored.leaf()
            file.branch = [entry for _, entry in stored.branch(file._leaf)]
            entries = stored.entries()
            file.name = session_name(entries)
        except BaseException:
            os.close(descriptor)
            raise
        file._descriptor = descriptor
        file._size = stored.size
        file.lost_lines = stored.lost_lines()
        if not stored.ends_with_newline:
            # A crash can leave half a line. It stays, and the next entry gets its own.
            file._unsaved = b"\n"
        return file, entries

    def close(self) -> None:
        """Let other processes have the file. Safe to repeat."""
        if self._descriptor is not None:
            os.close(self._descriptor)
            self._descriptor = None

    @property
    def exists(self) -> bool:
        return self._descriptor is not None

    @property
    def has_unsaved(self) -> bool:
        """Whether entries wait for the next one that is saved."""
        return bool(self._unsaved)

    def append(self, kind: str, /, *, save: bool = True, **fields: object) -> str:
        """Add an entry after the last one, and return its ID.

        Without `save` it waits for the next save.

        After an error the entry does not exist, neither in the file nor here, so that
        no later entry can name a parent that the file lacks.
        """
        while (entry_id := uuid.uuid4().hex[:8]) in self._ids:
            pass
        entry: Entry = {
            "type": kind,
            "id": entry_id,
            "parentId": self._leaf,
            "timestamp": _now(),
            **fields,
        }
        if self.persist:
            data = self._unsaved + _line(entry)
            if save:
                try:
                    self._write(data)
                except OSError as error:
                    raise SessionFileError(
                        f"Could not save the session to {self.path}: "
                        f"{error.strerror or error}. Fix that, or do not save the "
                        "session: use --no-session, or persist=False in the SDK."
                    ) from error
                data = b""
            self._unsaved = data
        self.branch.append(entry)
        self._ids.add(entry_id)
        self._leaf = entry_id
        return entry_id

    @contextmanager
    def together(self) -> Generator[None]:
        """Take back all entries of the block if one of them cannot be saved.

        Those that come before the last one must not be saved on their own.
        """
        leaf, length, unsaved = self._leaf, len(self.branch), self._unsaved
        try:
            yield
        except SessionFileError:
            self._leaf, self._unsaved = leaf, unsaved
            del self.branch[length:]
            raise

    def _write(self, data: bytes) -> None:
        descriptor = self._descriptor
        if descriptor is None:
            _make_folder(self.path, with_parents=self._has_own_folder)
            flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_EXCL
            descriptor = os.open(self.path, flags, 0o600)
        else:
            # Pi and editors do not know about the lock. A file that was deleted or moved
            # is an error too, instead of a session that goes nowhere.
            now = os.stat(self.path)
            if now.st_size != self._size or not os.path.samestat(
                now, os.fstat(descriptor)
            ):
                raise SessionFileError(
                    f"Another program has changed {self.path}, so ppi added nothing to "
                    "it. Open the session again to continue from what it holds now."
                )
        try:
            if self._descriptor is None:
                _lock(descriptor, self.path)
            rest = memoryview(data)
            while rest:
                rest = rest[os.write(descriptor, rest) :]
        except BaseException:
            # The next entry would join half a line, and pi would skip both.
            os.ftruncate(descriptor, self._size)
            if self._descriptor is None:
                os.close(descriptor)
                self.path.unlink()
            raise
        self._descriptor = descriptor
        self._size += len(data)


class ReadonlySession:
    """What an extension can read of its session. It always shows the present state."""

    def __init__(self, file: SessionFile) -> None:
        self._file = file

    @property
    def id(self) -> str:
        return self._file.id

    @property
    def file(self) -> Path | None:
        """None if the session is not saved. It exists once a prompt has been sent."""
        return self._file.path if self._file.persist else None

    @property
    def name(self) -> str | None:
        """What the user calls the session."""
        return self._file.name

    def get_branch(self) -> list[dict[str, Any]]:
        """Copies of the entries that lead to the present, oldest first.

        They are as in the session file, also those that are not saved yet. Those of
        `append_entry` have the `type` "custom", a `customType`, and the `data`, unless it
        was None. The entries of the audit are without their `change`, which can hold what
        another extension took out.
        """
        # shortcut: copies the whole branch on each call, add a filter by type when long
        # sessions make that slow.
        return json.loads(
            json.dumps([_without_change(entry) for entry in self._file.branch])
        )


def _without_change(entry: Entry) -> Entry:
    data = entry.get("data")
    if entry.get("customType") != "ppi.audit" or not isinstance(data, dict):
        return entry
    kept = {name: value for name, value in data.items() if name != "change"}
    return {**entry, "data": kept}


@dataclass
class _Stored:
    """The contents of a session file."""

    path: Path
    header: Entry
    lines: list[tuple[bytes, Entry | None]]
    """Every line that is not blank, with None for one that cannot be read."""
    size: int
    ends_with_newline: bool
    modified: float
    version: object = field(init=False)

    def __post_init__(self) -> None:
        # Pi's first version had no number.
        self.version = self.header.get("version") or 1

    def check_version(self) -> None:
        if self.version not in (1, 2, 3):
            raise SessionFileError(
                f"{self.path} has version {self.version!r} of the session format, and "
                "this version of ppi knows only 1 to 3. Update ppi to use it."
            )

    def entries(self) -> list[Entry]:
        """Those that are part of the tree, which excludes the header."""
        return [entry for _, entry in self._nodes()]

    def by_id(self) -> dict[str, tuple[bytes, Entry]]:
        return {str(entry["id"]): (line, entry) for line, entry in self._nodes()}

    def _nodes(self) -> Iterator[tuple[bytes, Entry]]:
        for line, entry in self.lines:
            if entry and entry.get("type") != "session":
                if isinstance(entry.get("id"), str):
                    yield line, entry

    def leaf(self) -> str | None:
        """As in pi, the last entry is where the conversation goes on."""
        last = None
        for _, entry in self._nodes():
            last = str(entry["id"])
        return last

    def branch(self, leaf: str | None) -> list[tuple[bytes, Entry]]:
        """The entries from the first one to this one.

        Pi ignores what comes before a missing one. Here that is an error, because the
        model would lose most of the conversation and nobody would know.
        """
        by_id = self.by_id()
        found: list[tuple[bytes, Entry]] = []
        while leaf:
            if leaf not in by_id:
                raise SessionFileError(
                    f"{self.path} is damaged: the entry {leaf!r} is missing or cannot "
                    "be read, and it links to all that came before. Restore the file "
                    "from a copy, or fork it from a message before the damage."
                )
            # Taken out, so that entries that link in a circle end here too.
            line, entry = by_id.pop(leaf)
            found.append((line, entry))
            parent = entry.get("parentId")
            leaf = str(parent) if parent else None
        return found[::-1]

    def lost_lines(self) -> int:
        """How many lines at the end cannot be read, apart from what a crash leaves.

        That is a single line without its line break.
        """
        lost = sum(1 for _ in takewhile(lambda line: not line[1], reversed(self.lines)))
        return lost if lost > 1 or self.ends_with_newline else 0

    def data(self) -> bytes:
        # Without its line break, half a line is still known as what a crash left.
        end = b"\n" if self.ends_with_newline else b""
        return b"\n".join(line for line, _ in self.lines) + end


def _read(path: Path) -> _Stored:
    try:
        with path.open("rb") as file:
            modified = os.fstat(file.fileno()).st_mtime
            data = file.read()
    except (OSError, ValueError) as error:
        _cannot_read(path, error)
    lines = [(line, _parse(line)) for line in data.split(b"\n") if line.strip()]
    header = next((entry for _, entry in lines if entry), {})
    if header.get("type") != "session" or not isinstance(header.get("id"), str):
        raise SessionFileError(
            f"{path} is not a session: it does not start with the header that ppi and "
            "pi write."
        )
    return _Stored(
        path, header, lines, len(data), data.endswith(b"\n"), modified=modified
    )


def _cannot_read(path: Path, error: OSError | ValueError) -> NoReturn:
    # A ValueError is about a NUL byte in the path.
    reason = getattr(error, "strerror", None) or error
    raise SessionFileError(f"Could not open the session {path}: {reason}.") from error


def _parse(line: bytes) -> Entry | None:
    try:
        entry = json.loads(
            line.decode("utf-8", "replace"),
            parse_float=_number,
            parse_constant=_not_json,
        )
    except (ValueError, RecursionError):
        return None
    return entry if isinstance(entry, dict) else None


def _number(text: str) -> float | None:
    """As in pi, null for a number like 1e999, which is Infinity and cannot be saved."""
    return number if math.isfinite(number := float(text)) else None


def _not_json(name: str) -> NoReturn:
    raise ValueError(f"{name} is not JSON")


def _migrate(stored: _Stored) -> None:
    """Convert versions 1 and 2 to 3, by pi's rules. Lines that are damaged stay."""
    stored.check_version()
    if stored.version == 3:
        return
    entries = [entry for _, entry in stored.lines if entry]
    if stored.version == 1:
        # The file was a plain list. Pi uses random IDs, but these stay the same when
        # the file is read again, so that they can be used to fork it.
        parent = None
        for number, entry in enumerate(entries):
            if entry.get("type") != "session":
                entry["id"], entry["parentId"] = f"{number:08x}", parent
                parent = entry["id"]
        for entry in entries:
            index = entry.get("firstKeptEntryIndex")
            if entry.get("type") == "compaction" and isinstance(index, int):
                if 0 < index < len(entries) and "id" in entries[index]:
                    entry["firstKeptEntryId"] = entries[index]["id"]
                    del entry["firstKeptEntryIndex"]
    for entry in entries:
        message = entry.get("message")
        if entry.get("type") == "message" and isinstance(message, dict):
            if message.get("role") == "hookMessage":
                message["role"] = "custom"
    stored.version = stored.header["version"] = 3
    stored.lines = [
        (_line(entry).removesuffix(b"\n") if entry else line, entry)
        for line, entry in stored.lines
    ]


def _directory(stored: _Stored) -> str:
    cwd = stored.header.get("cwd")
    if isinstance(cwd, str) and os.path.isabs(cwd):
        if os.path.isdir(normalized := _normalized(cwd)):
            return normalized
    raise SessionFileError(
        f"The directory of the session {stored.path} does not exist: {cwd!r}. Create it, "
        "or fork the session, which moves it to the current directory."
    )


def _normalized(cwd: str) -> str:
    """As in pi, without "..", and with links left as they are."""
    if not os.path.isabs(cwd):
        return cwd
    # Two slashes at the start would stay.
    return "/" + os.path.normpath(cwd).lstrip("/")


def current_directory() -> str:
    try:
        return os.getcwd()
    except FileNotFoundError:
        raise PpiError(
            "The current directory no longer exists. Change to another one."
        ) from None


def _sessions() -> Path:
    return Path.home() / ".ppi" / "sessions"


def _folder(cwd: str) -> Path:
    name = re.sub(r"[/\\:]", "-", re.sub(r"^[/\\]", "", cwd))
    return _sessions() / f"--{name}--"


def _new_session(cwd: str, **fields: object) -> tuple[Path, bytes]:
    """The path and the header of a session that starts now."""
    session_id, timestamp = str(uuid.uuid4()), _now()
    header = {
        "type": "session",
        "version": 3,
        "id": session_id,
        "timestamp": timestamp,
        "cwd": cwd,
        **fields,
    }
    name = f"{re.sub('[:.]', '-', timestamp)}_{session_id}.jsonl"
    return _folder(cwd) / name, _line(header)


def _make_folder(path: Path, *, with_parents: bool = False) -> None:
    # Sessions can hold secrets, so only the owner may read them. Without a home directory
    # something is wrong, so that is not created.
    for folder in reversed(path.parents if with_parents else path.parents[:3]):
        folder.mkdir(mode=0o700, exist_ok=True)


def _create(path: Path, data: bytes) -> Path:
    """Write a whole file or none, and add a number to the name if it is taken."""
    try:
        _make_folder(path)
        final, number = path, 0
        while True:
            try:
                os.close(os.open(final, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
                break
            except FileExistsError:
                number += 1
                final = path.with_name(f"{path.stem}-{number}{path.suffix}")
        try:
            # Only the owner can read this one too.
            descriptor, part = tempfile.mkstemp(dir=final.parent)
            try:
                with open(descriptor, "wb") as file:
                    file.write(data)
                os.replace(part, final)
            except BaseException:
                os.unlink(part)
                raise
        except BaseException:
            final.unlink()
            raise
    except OSError as error:
        raise SessionFileError(
            f"Could not save the copy in {path.parent}: {error.strerror or error}."
        ) from error
    return final


def _lock(descriptor: int, path: Path) -> None:
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SessionFileError(
            f"The session {path} is already open, here or in another process. Close it "
            "there first, or fork it."
        ) from None


def session_name(entries: list[Entry]) -> str | None:
    """As in pi, the last name counts, and an empty one takes the name away."""
    for entry in reversed(entries):
        if entry.get("type") == "session_info":
            name = entry.get("name")
            return (name.strip() or None) if isinstance(name, str) else None
    return None


def _sent_messages(entries: list[Entry]) -> Iterator[tuple[str, Entry]]:
    """The notes that an extension sent a message of the user, with the ID of it."""
    for entry in entries:
        data = entry.get("data")
        if (
            entry.get("customType") == "ppi.audit"
            and isinstance(data, dict)
            and data.get("kind") == "user_message_sent"
            and isinstance(data.get("extension"), str)
        ):
            yield str(data.get("entryId")), data


def senders(entries: list[Entry]) -> dict[str, str]:
    """The extensions that sent messages of the user, by the ID of the message."""
    return {id_: str(note["extension"]) for id_, note in _sent_messages(entries)}


def sent_on_their_own(entries: list[Entry]) -> set[str]:
    """The IDs of the messages of the user that extensions sent on their own.

    One that the user asked for by typing a command of the extension is not in it:
    that message is the request of the user.
    """
    return {id_ for id_, note in _sent_messages(entries) if "command" not in note}


def _is_user_message(entry: Entry) -> bool:
    message = entry.get("message")
    return (
        entry.get("type") == "message"
        and isinstance(message, dict)
        and message.get("role") == "user"
    )


def _message_text(entry: Entry) -> str:
    message = entry.get("message")
    return content_text(message.get("content")) if isinstance(message, dict) else ""


def content_text(content: object, separator: str = "") -> str:
    """The text of a message, which pi stores as text or as a list of blocks.

    It only says that there is an image, and then each block is on a line of its own.
    """
    if isinstance(content, str):
        return content
    blocks = content if isinstance(content, list) else []
    texts: list[object] = []
    for block in blocks:
        if isinstance(block, dict) and block.get("type") == "text":
            texts.append(block.get("text"))
        elif isinstance(block, dict) and block.get("type") == "image":
            texts.append(f"[image: {block.get('mimeType')}]")
            separator = "\n"
    return separator.join(text for text in texts if isinstance(text, str))


def _now() -> str:
    now = datetime.now(UTC).isoformat(timespec="milliseconds")
    return now.replace("+00:00", "Z")


def _line(entry: Entry) -> bytes:
    text = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
    # Text can hold half a surrogate pair, which UTF-8 cannot. This escapes it the
    # way JSON.stringify does.
    return text.encode("utf-8", "backslashreplace") + b"\n"
