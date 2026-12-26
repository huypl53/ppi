"""Finds the files that the user wants to name in a message."""

import asyncio
import heapq
import os
import subprocess
import unicodedata
from collections import deque
from contextlib import suppress
from itertools import islice
from typing import NamedTuple

LISTED = 200_000
"""How many files a search looks at, so that one of the whole disk comes to an end."""

SHOWN = 50


class Found(NamedTuple):
    paths: list[str]
    """Those of directories end with a slash."""
    note: str = ""
    """That there are more."""


class FileSearch:
    """Searches below one directory, which is read once, by a thread.

    Without what git ignores. Without git, hidden directories are left out.
    """

    def __init__(self, directory: str, folder: str) -> None:
        """`folder` is a path in `directory`, and what is found begins with it."""
        self.folder = folder
        self._path = os.path.join(directory, folder)
        self._typed = ""
        """What the last search is for."""
        self._is_stopped = False
        self._git: subprocess.Popen[bytes] | None = None
        self._is_cut = False
        self._listing = asyncio.create_task(asyncio.to_thread(self._list))

    async def find(self, typed: str) -> Found:
        """What has every part of `typed`, the best first. A later call ends this one."""
        self._typed = typed
        paths = await asyncio.shield(self._listing)
        return await asyncio.to_thread(self._match, paths, typed)

    def stop(self) -> None:
        """Read no further, because nobody searches any more."""
        self._is_stopped = True
        if self._git:
            self._git.kill()

    def _list(self) -> list[tuple[str, str]]:
        """Each path, and how it is compared."""
        paths = self._list_with_git()
        if paths is None:
            paths = self._walk()
        return [(path, _folded(path)) for path in paths]

    def _list_with_git(self) -> list[str] | None:
        # A repository can name a program as its `fsmonitor`, which git would run.
        command = ["git", "-c", "core.fsmonitor=false", "ls-files", "-z"]
        command += ["--cached", "--others", "--exclude-standard"]
        try:
            process = subprocess.Popen(
                command,
                cwd=self._path,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            return None
        self._git = process
        output, count = bytearray(), 0
        with process:
            assert process.stdout
            while not self._is_stopped and (
                data := os.read(process.stdout.fileno(), 1 << 16)
            ):
                output += data
                count += data.count(0)
                if count > LISTED:
                    self._is_cut = True
                    break
            else:
                if not self._is_stopped and process.wait():
                    return None
            process.kill()
        files = os.fsdecode(bytes(output)).split("\0")[:-1][:LISTED]
        # Git does not list directories. A file with a conflict comes more than once.
        paths = dict.fromkeys(files)
        for path in files:
            while path := path.rstrip("/").rpartition("/")[0]:
                if f"{path}/" in paths:
                    break
                paths[f"{path}/"] = None
        return list(paths)

    def _walk(self) -> list[str]:
        paths: list[str] = []
        # The nearest first, in case that there are too many.
        folders = deque([""])
        while folders and not self._is_cut:
            folder = folders.popleft()
            path = os.path.join(self._path, folder)
            with suppress(OSError), os.scandir(path) as entries:
                for entry in entries:
                    if self._is_stopped:
                        return []
                    if len(paths) == LISTED:
                        self._is_cut = True
                        break
                    # Links are not followed, because one can lead to its own parent.
                    is_folder = entry.is_dir(follow_symlinks=False)
                    if entry.name == ".git" or (
                        is_folder and entry.name.startswith(".")
                    ):
                        continue
                    paths.append(folder + entry.name + "/" * is_folder)
                    if is_folder:
                        folders.append(paths[-1])
        return paths

    def _match(self, paths: list[tuple[str, str]], typed: str) -> Found:
        whole = _folded(typed)
        parts = whole.split("/")
        fitting: list[tuple[bool, int, int, int, str]] = []
        for path, folded in paths:
            if self._typed != typed:
                return Found([])
            if all(part in folded for part in parts):
                parent, _, name = folded.rstrip("/").rpartition("/")
                fits = (
                    name == parts[-1],
                    name.startswith(parts[-1]),
                    parts[-1] in name,
                )
                rank = fits.index(True) if any(fits) else len(fits)
                depth = parent.count("/") + bool(parent)
                fitting.append((whole not in folded, rank, depth, len(path), path))
        # Not sorted, which would hold up all other threads for too long.
        heapq.heapify(fitting)
        found: list[str] = []
        while fitting and len(found) <= SHOWN and self._typed == typed:
            if path := _existing(self._path, heapq.heappop(fitting)[-1]):
                found.append(self.folder + path)
        note = _note(found)
        if self._is_cut and not note:
            note = f"Only {LISTED:,} files were searched. There are more."
        return Found(found[:SHOWN], note)


def complete_path(directory: str, typed: str) -> Found:
    """The paths that begin with what the user typed, which can also be `~/` or `/`."""
    folder, slash, name = typed.rpartition("/")
    if typed == "~" or name == "..":
        return Found([f"{typed}/"])
    folder += slash
    path = os.path.join(directory, os.path.expanduser(folder))
    start = _folded(name)
    names: list[str] = []
    with suppress(OSError), os.scandir(path) as entries:
        names += (
            entry.name
            for entry in entries
            if _folded(entry.name).startswith(start)
            # As in a shell.
            and (name.startswith(".") or not entry.name.startswith("."))
        )
    existing = filter(None, (_existing(path, name) for name in sorted(names)))
    found = [folder + name for name in islice(existing, SHOWN + 1)]
    return Found(found[:SHOWN], _note(found))


def quoted(path: str) -> str:
    """The path as one word."""
    if not any(character.isspace() for character in path):
        return path
    return f"'{path}'" if '"' in path else f'"{path}"'


def _note(found: list[str]) -> str:
    is_more = len(found) > SHOWN
    return "There are more. Type more of the path to see them." if is_more else ""


def _existing(directory: str, path: str) -> str | None:
    """The path, with a slash if it is a directory. None if it has gone."""
    # A name that is no text cannot be sent, and changed like this it does not exist.
    path = path.encode(errors="ignore").decode()
    full = os.path.join(directory, path)
    if not os.path.lexists(full):
        return None
    return path if path.endswith("/") or not os.path.isdir(full) else f"{path}/"


def _folded(text: str) -> str:
    # The same letter can be stored with its accent or as two characters.
    return unicodedata.normalize("NFC", text.casefold())
