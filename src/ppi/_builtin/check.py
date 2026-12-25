"""Run a check on a file right after `edit` or `write` changed it.

So the model learns of a syntax error, a wrong name or import, or what the linter says
from the result of the change that made it, and not some calls later. What the check
says is added to that result, which stays no error: the file was changed. A command that
cannot be run is told to the user once, and not to the model.
"""

import os
import re
import shutil

from ppi import (
    ExtensionAPI,
    ExtensionContext,
    SettingsError,
    ToolResultEvent,
    ToolResultPatch,
    truncate_output,
)

COMMANDS = "checkCommands"
TIMEOUT = "checkTimeout"
DEFAULT_TIMEOUT = 10
CHANGES = ("edit", "write")
NOT_RUNNING = (126, 127)
"""The statuses of a shell for a command that it could not run."""
ENV = "/usr/bin/env"
"""
`env` puts `FILE` into the environment of the command. The path is never in the text
of the command, where a file name could run something, only in the arguments of `env`.
"""


def extension(pi: ExtensionAPI) -> None:
    settings = pi.get_settings()
    commands = _commands(settings.get(COMMANDS, {}))
    timeout = _timeout(settings.get(TIMEOUT, DEFAULT_TIMEOUT))
    told: set[str] = set()
    """The commands that could not be run, told to the user once in a session."""
    shell = shutil.which("/bin/bash") or shutil.which("bash") or "sh"

    @pi.on("tool_result")
    async def _(
        event: ToolResultEvent, ctx: ExtensionContext
    ) -> ToolResultPatch | None:
        if event["toolName"] not in CHANGES or event["isError"]:
            return None
        given = event["input"].get("path")
        if not isinstance(given, str):
            return None
        # Names only: nothing here looks at the disk.
        if given.startswith("~/"):
            given = os.path.expanduser(given)  # noqa: ASYNC240
        path = os.path.normpath(os.path.join(ctx.cwd, given))  # noqa: ASYNC240
        relative, name = os.path.relpath(path, ctx.cwd), os.path.basename(path)  # noqa: ASYNC240
        added = ""
        for is_path, pattern, command in commands:
            if not pattern.fullmatch(relative if is_path else name):
                continue
            if note := await _run(pi, command, path, ctx, shell, timeout, told):
                added += f"\n\n{note}"
        if not added:
            return None
        content = list(event["content"])
        # One text, as `bash` gives one, with what the change said first.
        if content and content[-1].get("type") == "text":
            content[-1] = {**content[-1], "text": content[-1]["text"] + added}
        else:
            content.append({"type": "text", "text": added})
        return {"content": content}


async def _run(
    pi: ExtensionAPI,
    command: str,
    path: str,
    ctx: ExtensionContext,
    shell: str,
    timeout: float,  # noqa: ASYNC109, it does not raise
    told: set[str],
) -> str:
    """What to add to the result about one command, or nothing if it ended with 0."""
    result = await pi.exec(
        ENV,
        [f"FILE={path}", shell, "-c", command],
        signal=ctx.signal,
        timeout=timeout,
        cwd=ctx.cwd,
    )
    if ctx.signal.cancelled:
        return ""
    if result.truncated:
        return f'"{command}" was stopped, because it did not stop writing output.'
    if result.killed:
        return (
            f'"{command}" was stopped after {timeout:g} seconds, with all it started.'
        )
    if result.code in NOT_RUNNING:
        # Told to the user once, and not to the model: it cannot repair a tool that
        # is not installed.
        if command not in told:
            told.add(command)
            ctx.ui.notify(
                f'The check "{command}" cannot be run (status {result.code}). '
                f"{result.stderr.strip()}",
                "warning",
            )
        return ""
    if result.code == 0:
        return ""
    output = "\n".join(part for part in (result.stdout, result.stderr) if part.strip())
    text = truncate_output(output, "the rest is cut")
    return (
        f'"{command}" ended with status {result.code}:\n{text}'
        if text
        else f'"{command}" ended with status {result.code}.'
    )


def _pattern(glob: str) -> str:
    """As in a shell, `*` and `?` do not match a `/`, and `**` does."""
    parts = []
    for part in re.split(r"(\*\*/|\*\*|\*|\?|\[.+?\])", glob):
        if part == "**/":
            parts.append("(.*/)?")
        elif part == "**":
            parts.append(".*")
        elif part == "*":
            parts.append("[^/]*")
        elif part == "?":
            parts.append("[^/]")
        elif part.startswith("[") and part.endswith("]"):
            # As in a shell, `!` at the start of a class negates it.
            inner = part[1:-1].replace("\\", "\\\\")
            parts.append(f"[{re.sub('^!', '^', inner)}]")
        else:
            parts.append(re.escape(part))
    return "".join(parts)


def _commands(given: object) -> list[tuple[bool, re.Pattern[str], str]]:
    """Whether each pattern is for the whole path, the pattern, and its command."""
    if not isinstance(given, dict):
        raise SettingsError(
            f'"{COMMANDS}" in the settings must be an object that maps a pattern for '
            f'the path to a shell command, such as {{"*.py": "ruff check \\"$FILE\\""}}, '
            f"not {given!r}."
        )
    commands = []
    for glob, command in given.items():
        if not isinstance(command, str) or not command.strip():
            raise SettingsError(
                f'"{COMMANDS}" in the settings must map "{glob}" to a shell command '
                f"as text that is not empty, not {command!r}."
            )
        try:
            pattern = re.compile(_pattern(str(glob)), re.DOTALL)
        except re.error as error:
            raise SettingsError(
                f'"{COMMANDS}" in the settings has the pattern "{glob}", which cannot '
                f"be used: {error.msg}."
            ) from None
        commands.append(("/" in str(glob), pattern, command))
    return commands


def _timeout(given: object) -> float:
    if isinstance(given, bool) or not isinstance(given, int | float) or given <= 0:
        raise SettingsError(
            f'"{TIMEOUT}" in the settings must be a number of seconds above 0, '
            f"not {given!r}."
        )
    return float(given)
