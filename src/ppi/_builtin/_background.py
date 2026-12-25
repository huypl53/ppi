"""One command that runs in the background, and what is kept of it.

Kept apart from the extension so that tests can follow a job without a session. It runs
through the `exec` of the public API, so that what the permission of a project covers is
decided in one place, and so that a command of a job is ended the way `exec` ends one.
"""

import asyncio
import contextlib
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from typing import Literal

from ppi import CancelSignal, ExtensionAPI

HOW = {
    "exited": "done",
    "stopped": "stopped",
    "timed out": "timed out",
    "cancelled": "stopped",
}

LOG_ABOVE = 50 * 1024
"""From this many characters on, the whole output is kept in a file, as `bash` does."""


@dataclass
class Job:
    """What is still kept of one command that runs in the background."""

    command: str
    number: int
    status: Literal["running", "done", "failed", "stopped"] = "running"
    stdout: str = ""
    """The end of what it wrote, as `bash` would return it."""
    log: str | None = None
    """Where the whole output is, once there is too much to keep."""
    code: int | None = None
    how: str = "exited"
    stop: CancelSignal = field(default_factory=CancelSignal)
    work: asyncio.Task[None] | None = None

    def report(self) -> str:
        text = self.stdout or "(no output)"
        if self.log:
            text += f"\n\n[Full output: {self.log}]"
        return text


def cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


def printable(text: str) -> str:
    """What a command says can hold anything, also what controls the terminal."""
    return "".join(c if c.isprintable() else ascii(c)[1:-1] for c in text)


def label(job: Job) -> str:
    return f'#{job.number} "{cut(printable(" ".join(job.command.split())), 40)}"'


async def start(
    pi: ExtensionAPI,
    command: str,
    cwd: str,
    jobs: list[Job],
    limit: int,
    number: int,
    tell: "asyncio.Queue[Job]",
) -> Job:
    """Start it, refuse if there are too many, and never raise for the command itself."""
    if len([job for job in jobs if job.status == "running"]) >= limit:
        raise ValueError(
            f"There are already {limit} background jobs running, which is the most. "
            "Stop one with job_stop, or wait for one to end."
        )
    job = Job(command, number)
    jobs.append(job)

    async def work() -> None:
        shell = shutil.which("/bin/bash") or shutil.which("bash") or "sh"
        result = await pi.exec(shell, ["-c", command], signal=job.stop, cwd=cwd)
        job.code, job.how = result.code, "stopped" if result.killed else "exited"
        # What went to stderr is part of what the model would read from `bash`.
        text = result.stdout + result.stderr
        if len(text) > LOG_ABOVE:
            # Only the owner can read it, and nobody deletes it, as `bash` does.
            descriptor, path = tempfile.mkstemp(prefix="ppi-job-", suffix=".log")
            with os.fdopen(descriptor, "w", encoding="utf-8") as file:
                file.write(text)
            job.log = path
        job.stdout = text[-LOG_ABOVE:]
        job.status = "stopped" if result.killed else "failed" if result.code else "done"
        tell.put_nowait(job)

    job.work = asyncio.create_task(work())
    return job


async def stop(job: Job) -> bool:
    """Ask it to end, and return whether it still ran."""
    if job.status != "running":
        return False
    job.stop.set()
    if job.work:
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait([job.work])
    return True
