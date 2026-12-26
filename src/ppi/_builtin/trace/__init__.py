"""Shows a session in the browser.

The page comes from a viewer for sessions of pi, distilled to what those of ppi need.
"""

import asyncio
import stat
import webbrowser
from contextlib import suppress
from datetime import datetime
from pathlib import Path

from ppi import (
    CommandContext,
    ExtensionAPI,
    ExtensionContext,
    PpiError,
    SessionInfo,
    SessionShutdownEvent,
    session_info,
)

from .reader import first_message
from .server import Server

OFFERED = 20
"""How many of the latest sessions the menu has."""


def saved_sessions() -> list[SessionInfo]:
    """Those of all directories, latest first. `list_sessions` has only the current one."""
    # shortcut: reads every file in full, keep an index when many sessions make it slow.
    found = []
    for path in Path.home().glob(".ppi/sessions/*/*.jsonl"):
        try:
            # Reading a pipe would wait forever.
            if path.is_file():
                found.append(session_info(path))
        except (PpiError, OSError):
            continue
    return sorted(found, key=lambda info: info.modified, reverse=True)


def find_session(name: str) -> Path:
    """By its path or the start of its ID, as for `--session`. Raises a PpiError."""
    if "/" in name or name.endswith(".jsonl"):
        path = Path(name).expanduser()
        if path.exists() and not path.is_file():
            raise PpiError(f"{path} is not a file. Give the path of a session.")
        return session_info(path).path
    found = [info for info in saved_sessions() if info.id.startswith(name)]
    found = [info for info in found if info.id == name] or found
    if len(found) > 1:
        paths = "\n".join(str(info.path) for info in found)
        raise PpiError(f"Several sessions have the ID {name}. Give a path:\n{paths}")
    if not found:
        raise PpiError(
            f"No session has the ID {name}. `ppi -p /trace` lists them all, or give the "
            "path of one."
        )
    return found[0].path


def latest_sessions(typed: str) -> dict[str, str]:
    """Those whose ID starts with that, by ID, with their time and first message."""
    found: list[tuple[float, Path]] = []
    for path in Path.home().glob(".ppi/sessions/*/*.jsonl"):
        # The name of the file ends in the ID, so that not every file must be read.
        if path.stem.rpartition("_")[2].startswith(typed):
            with suppress(OSError):
                status = path.stat()
                # Reading a pipe would wait forever.
                if stat.S_ISREG(status.st_mode):
                    found.append((status.st_mtime, path))
    offered: dict[str, str] = {}
    for modified, path in sorted(found, reverse=True)[:OFFERED]:
        with suppress(OSError, ValueError, RecursionError):
            id_, message = first_message(path)
            time = datetime.fromtimestamp(modified).strftime("%Y-%m-%d %H:%M")
            offered.setdefault(id_, f"{time}  {shortened(message)}")
    return offered


def shortened(title: str) -> str:
    return " ".join(title[:500].split())[:80]


def describe(info: SessionInfo) -> str:
    title = info.name or next(iter(info.user_messages.values()), "(no messages)")
    time = info.modified.astimezone().strftime("%Y-%m-%d %H:%M")
    return f"{time}  {info.id[:8]}  {shortened(title)}  ({info.cwd})"


def open_browser(address: str) -> None:
    try:
        browser = webbrowser.get()
        # A plain one runs in the terminal, which belongs to the conversation.
        if type(browser) is not webbrowser.GenericBrowser:
            browser.open(address)
    except (webbrowser.Error, OSError):
        pass  # The address is on the screen.


def extension(pi: ExtensionAPI) -> None:
    server: Server | None = None

    @pi.on("session_shutdown")
    def stop(event: SessionShutdownEvent, ctx: ExtensionContext) -> None:
        nonlocal server
        if server:
            server.close()
            server = None

    async def complete(typed: str) -> dict[str, str]:
        return await asyncio.to_thread(latest_sessions, typed)

    @pi.register_command("trace", completions=complete)
    async def trace(arguments: str, ctx: CommandContext) -> None:
        """Show this session in the browser, or another one by its path or ID"""
        nonlocal server
        name = arguments.strip()
        try:
            if name:
                path = await asyncio.to_thread(find_session, name)
            elif ctx.has_ui:
                path = ctx.session.file
                if path is None:
                    raise PpiError(
                        "This session is not saved, so there is nothing to show. Start "
                        "ppi without --no-session."
                    )
                if not path.exists():
                    ctx.ui.notify("Nothing is saved yet. Send a prompt first.")
                    return
            else:
                infos = await asyncio.to_thread(saved_sessions)
                lines = [describe(info) for info in infos]
                ctx.ui.notify("\n".join(lines) or "There is no session yet.")
                return
            try:
                server = server or Server()
            except OSError as error:
                raise PpiError(
                    f"Could not listen on 127.0.0.1: {error.strerror}."
                ) from error
        except PpiError as error:
            if not ctx.has_ui:
                raise  # For the exit status.
            # Raising would add an entry about it to the session.
            ctx.ui.notify(str(error), "error")
            return
        address = server.address(path)
        if ctx.has_ui:
            ctx.ui.notify(f"The session is at {address}")
            await asyncio.to_thread(open_browser, address)
        else:
            ctx.ui.notify(f"The session is at {address} until you press Ctrl-C.")
            await ctx.signal.wait()
