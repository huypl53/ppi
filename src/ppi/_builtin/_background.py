"""Runs one command in the background, with the output and the end that the model sees.

Kept apart from the tool so that tests can follow a job without a session.
"""

import asyncio
import contextlib
import shutil
from dataclasses import dataclass, field
from typing import Literal

from ppi._signal import CancelSignal
from ppi._tools import _Output, _run_process

HOW = {
    "exited": "The command is done",
    "stopped": "The command was stopped",
    "timed out": "The command timed out",
    "cancelled": "The command was stopped",
}


@dataclass
class Job:
    """What is still kept of one command that runs in the background."""

    command: str
    number: int
    status: Literal["running", "done", "failed", "stopped"] = "running"
    output: _Output = field(default_factory=_Output)
    stop: CancelSignal = field(default_factory=CancelSignal)
    work: asyncio.Task[None] | None = None
    log: str | None = None
    """Where the whole output is, once there is too much to keep."""
    code: int | None = None
    how: str = "exited"

    def report(self) -> str:
        """The end of the output, as `bash` would return it."""
        text = self.output.text() or "(no output)"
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
        ended = await _run_process(
            [shutil.which("/bin/bash") or shutil.which("bash") or "sh", "-c", command],
            cwd,
            [job.stop],
            None,
            job.output,
        )
        job.code, job.how = ended.status, ended.how
        job.status = (
            "stopped"
            if ended.how in ("stopped", "cancelled")
            else "failed"
            if ended.status
            else "done"
        )
        job.log = job.output.saved_to
        tell.put_nowait(job)

    job.work = asyncio.create_task(work())
    return job


async def stop(job: Job) -> bool:
    """Ask it to end, end it the way `_run_process` does, and return whether it ran."""
    if job.status != "running":
        return False
    job.stop._set()
    if job.work:
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait([job.work])
    return True
