"""Commands that run in the background while the conversation goes on.

The model starts one with `job_start`, sees what it has written so far with
`job_output`, and stops it with `job_stop`. When one ends, the model is told of it with
a message. `/jobs` shows them all to the user, and the status line how many run.
"""

import asyncio
import itertools
from typing import Any

from ppi import (
    CommandContext,
    ExtensionAPI,
    SettingsError,
    ToolContext,
)

from ._background import HOW, Job, cut, label, printable, start, stop

NAME = "background"
"""Of the extension, and of the message and the entry that tell of a job."""

MAX_RUNNING = 4
"""How many jobs can run at once, unless `backgroundJobs` in the settings says more."""

SETTING = "backgroundJobs"

DESCRIPTION = """\
Start a bash command that runs in the background, in the directory of the conversation, \
and answer at once with its number. Use it for a command that takes long and whose \
result is not needed for the next step. Do not start one for a command that the next \
step needs, or that takes no time. When it ends, a message tells you its number, its \
exit status and the end of its output, as job_start would have returned it. See what a \
job has written so far with job_output, and stop it with job_stop. At most {limit} run \
at once."""
TOOL_OUTPUT = (
    "Show what a background job has written so far, as its full report, and whether it "
    "still runs. Give the number that job_start returned, or nothing to see the end of "
    "the output of every job that has run."
)
TOOL_STOP = (
    "Stop a background job and all that it started, by the number that job_start "
    "returned. What it has changed stays. The end of its output is told of as usual."
)
END = """\
[Automatic message from the background tool, not from the user]
Background job {label} is over: exit code {code}.
{output}"""
FAILED = """\
[Automatic message from the background tool, not from the user]
Background job {label} failed: exit code {code}.
{output}"""
STOPPED = """\
[Automatic message from the background tool, not from the user]
Background job {label} was stopped: exit code {code}.
{output}"""


def extension(pi: ExtensionAPI) -> None:
    limit = pi.get_settings().get(SETTING, MAX_RUNNING)
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise SettingsError(
            f'"{SETTING}" in the settings must be a number of at least 1, not {limit!r}.'
        )
    jobs: list[Job] = []
    numbers = itertools.count(1)
    ended: asyncio.Queue[Job] = asyncio.Queue()
    """The jobs that have ended since the model was last told of them."""
    waiting: list[Job] = []
    """The jobs that wait, because the model was busy when they ended."""

    def number_of(argument: str) -> int:
        try:
            return int(printable(argument.strip()).removeprefix("#"))
        except ValueError:
            raise ValueError(
                f"The number of the job must be a number, not {cut(argument, 40)!r}. "
                "job_start returns it."
            ) from None

    def one(argument: str) -> Job:
        if not (found := [job for job in jobs if job.number == number_of(argument)]):
            raise ValueError(
                f"There is no job {cut(argument, 40)!r}. job_start returns the numbers, "
                "/jobs shows them to the user."
            )
        return found[0]

    def announce(job: Job) -> str:
        """What the model and the user are told when a job has ended."""
        if job.status == "stopped":
            text = STOPPED
        elif job.status == "failed":
            text = FAILED
        else:
            text = END
        return text.format(label=label(job), code=job.code, output=job.report())

    def tell_of(job: Job) -> None:
        """Send the end of a job to the model, and show it to the user."""
        ended.put_nowait(job)
        pi.send_user_message(
            announce(job),
            # While the agent works, the message comes when it would otherwise stop.
            deliver_as=None if pi.get_flag("_idle") else "followUp",
        )

    async def watch() -> None:
        while True:
            job = await ended.get()
            waiting.append(job)

    def show(ctx: Any) -> None:
        running = [job for job in jobs if job.status == "running"]
        ctx.ui.set_status(
            NAME,
            f"{len(running)} background job{'s' if len(running) != 1 else ''} running"
            if running
            else None,
        )

    async def job_start(command: str, ctx: ToolContext) -> str:
        """Start a command that runs in the background."""
        if not command.strip():
            raise ValueError("The command is empty. Say what job_start has to run.")
        job = await start(command, ctx.cwd, jobs, limit, next(numbers), ended)
        pi.append_entry(
            NAME, {"number": job.number, "command": command, "log": job.log}
        )
        ctx.progress(f"#{job.number} started")
        return f"Started background job {label(job)}. It runs now."

    async def job_output(argument: str = "") -> str:
        """Show the output of a background job so far."""
        if argument.strip():
            return announce_with_state(one(argument))
        if not jobs:
            return "There is no background job."
        return "\n\n".join(
            announce_with_state(job) for job in jobs if job.status != "running"
        )

    def announce_with_state(job: Job) -> str:
        if job.status == "running":
            return f"Job {label(job)} still runs. Its output so far:\n{job.report()}"
        return announce(job)

    async def job_stop(argument: str, ctx: ToolContext) -> str:
        """Stop a background job and all that it started."""
        job = one(argument)
        if not await stop(job):
            return f"Job {label(job)} was already over."
        if job.work:
            await job.work
        return announce(job)

    pi.register_tool(
        job_start,
        description=DESCRIPTION.format(limit=limit),
        parameters={
            "type": "object",
            "required": ["command"],
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute"}
            },
        },
        prompt_snippet="Start a command that runs in the background",
    )
    pi.register_tool(job_output)
    pi.register_tool(job_stop)

    @pi.register_command("jobs")
    def show_jobs(args: str, ctx: CommandContext) -> None:
        """List the background jobs of this session, those that run first"""
        lines = []
        for job in sorted(jobs, key=lambda one: one.status != "running"):
            state = "running" if job.status == "running" else HOW[job.how].lower()
            lines.append(f"{label(job)} · {state} · exit code {job.code}")
            lines.append(f"  {job.log or '(no log)'}")
        ctx.ui.notify("\n".join(lines) or "This session has no background jobs.")
