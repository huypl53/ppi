"""Session files in pi's JSONL format, version 3, as pi 1.11.0 writes them."""

import json
import os
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path

from ppi._types import SessionFileError


class SessionFile:
    """Appends entries to one file, which is created by the first saved entry."""

    def __init__(self, cwd: str) -> None:
        session_id = str(uuid.uuid4())
        timestamp = _now()
        folder = re.sub(r"[/\\:]", "-", re.sub(r"^[/\\]", "", cwd))
        name = f"{re.sub('[:.]', '-', timestamp)}_{session_id}.jsonl"
        self.path = Path.home() / ".ppi" / "sessions" / f"--{folder}--" / name
        self._created = False
        self._ids: set[str] = set()
        self._leaf: str | None = None
        self._unsaved = _line(
            {
                "type": "session",
                "version": 3,
                "id": session_id,
                "timestamp": timestamp,
                "cwd": cwd,
            }
        )

    def append(self, kind: str, *, save: bool = True, **fields: object) -> str:
        """Add an entry after the last one, and return its ID.

        Without `save` it waits for the next save.

        After an error the entry does not exist, neither in the file nor here, so that
        no later entry can name a parent that the file lacks.
        """
        while (entry_id := uuid.uuid4().hex[:8]) in self._ids:
            pass
        data = self._unsaved + _line(
            {
                "type": kind,
                "id": entry_id,
                "parentId": self._leaf,
                "timestamp": _now(),
                **fields,
            }
        )
        if save:
            try:
                self._write(data)
            except OSError as error:
                raise SessionFileError(
                    f"Could not save the session to {self.path}: "
                    f"{error.strerror or error}. Fix that, or do not save the session: "
                    "use --no-session, or persist=False in the SDK."
                ) from error
            data = b""
        self._unsaved = data
        self._ids.add(entry_id)
        self._leaf = entry_id
        return entry_id

    def _write(self, data: bytes) -> None:
        # Sessions can hold secrets, so only the owner may read them.
        flags = os.O_WRONLY | os.O_APPEND
        if not self._created:
            flags |= os.O_CREAT | os.O_EXCL
            for folder in reversed(self.path.parents[:3]):
                folder.mkdir(mode=0o700, exist_ok=True)
        # Opened every time and never created again, so that a file that was deleted
        # or moved is an error instead of a session that goes nowhere.
        descriptor = os.open(self.path, flags, 0o600)
        try:
            size = os.fstat(descriptor).st_size
            try:
                rest = memoryview(data)
                while rest:
                    rest = rest[os.write(descriptor, rest) :]
            except BaseException:
                # The next entry would join half a line, and pi would skip both.
                os.ftruncate(descriptor, size)
                if not self._created:
                    self.path.unlink()
                raise
        finally:
            os.close(descriptor)
        self._created = True


def _now() -> str:
    now = datetime.now(UTC).isoformat(timespec="milliseconds")
    return now.replace("+00:00", "Z")


def _line(entry: dict[str, object]) -> bytes:
    text = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
    # Text can hold half a surrogate pair, which UTF-8 cannot. This escapes it the
    # way JSON.stringify does.
    return text.encode("utf-8", "backslashreplace") + b"\n"
