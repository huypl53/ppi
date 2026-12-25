"""Commands that run in the background while the conversation goes on.

The model starts one with `job_start`, sees what one has written so far with
`job_output`, and stops one with `job_stop`. When one ends, a message tells the model
its number, its exit status and the end of its output, whether the agent was working or
not. `/jobs` shows all of them to the user, and the status line how many run.
"""

import asyncio
import itertools
from typing import Any

from ppi import (
    CommandContext,
    ExtensionAPI,
    ExtensionContext,
    NewCustomMessage,
    SessionShutdownEvent,
    SessionStartEvent,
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
and return at once with its number. Use it for a command that takes long and whose \
result is not needed for the next step. Do not start one for a command that the next \
step needs, or that takes no time. When a job ends, a message tells you its number, its \
exit status and the end of its output. See what a job has written so far with \
job_output, and stop it with job_stop. At most {limit} run at once."""
TOOL_OUTPUT = (
    "Show what a background job has written so far, and whether it still runs. Give the "
    "number that job_start returned, or nothing to see the output of every job."
)
TOOL_STOP = (
    "Stop a background job and all that it started, by the number that job_start "
    "returned. What it has changed stays. Its output is told of as usual."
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
STILL = "Job {label} still runs. Its output so far:\n{output}"


def extension(pi: ExtensionAPI) -> None:
    limit = pi.get_settings().get(SETTING, MAX_RUNNING)
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise SettingsError(
            f'"{SETTING}" in the settings must be a number of at least 1, not {limit!r}.'
        )
    jobs: list[Job] = []
    numbers = itertools.count(1)
    ended: asyncio.Queue[Job] = asyncio.Queue()
    """The jobs whose end the model has not been told of yet."""
    watcher: asyncio.Task[None] | None = None

    def number_of(argument: str) -> int:
        try:
            return int(printable(argument.strip()).removeprefix("#"))
        except ValueError:
            raise ValueError(
                f"The number of a job must be a number, not {cut(argument, 40)!r}. "
                "job_start returns it."
            ) from None

    def one(argument: str) -> Job:
        if not (found := [job for job in jobs if job.number == number_of(argument)]):
            raise ValueError(
                f"There is no job {cut(argument, 40)!r}. job_start returns the numbers, "
                "and /jobs shows them to the user."
            )
        return found[0]

    def announce(job: Job) -> str:
        """What the model and the user are told once a job has ended."""
        text = {"stopped": STOPPED, "failed": FAILED}.get(job.status, END)
        return text.format(label=label(job), code=job.code, output=job.report())

    def show(job: Job, state: str) -> None:
        pi.append_entry(
            NAME, {"number": job.number, "command": job.command, "state": state}
        )

    def tell_of(job: Job) -> None:
        """Send the end of a job to the model, and save it for `/jobs`."""
        if watcher and watcher.done():
            return
        show(job, job.status)
        message: NewCustomMessage = {
            "customType": NAME,
            "content": announce(job),
            "display": True,
        }
        # A message that does not make the agent go on would only come with the next
        # prompt. The end of a job is its answer, so it starts one if none runs.
        pi.send_message(message, trigger_turn=True)

    async def watch() -> None:
        while True:
            tell_of(await ended.get())

    async def job_start(arguments: dict[str, object], ctx: ToolContext) -> str:
        """Start a command that runs in the background."""
        command = str(arguments.get("command", ""))
        if not command.strip():
            raise ValueError("The command is empty. Say what job_start has to run.")
        job = await start(pi, command, ctx.cwd, jobs, limit, next(numbers), ended)
        start_watching()
        show(job, "started")
        ctx.progress(f"{label(job)} started")
        return f"Started background job {label(job)}. It runs now."

    def start_watching() -> None:
        """Tell the model of the end of a job, also after the tools of a reply."""
        nonlocal watcher
        if watcher is None:
            watcher = asyncio.create_task(watch())

    async def job_output(ctx: ToolContext, argument: str = "") -> str:
        """Show what a background job has written so far."""
        if argument.strip():
            job = one(argument)
            if job.status != "running":
                return announce(job)
            return STILL.format(label=label(job), output=job.report())
        if not jobs:
            return "There is no background job."
        return "\n\n".join(announce_with_state(job) for job in jobs)

    def announce_with_state(job: Job) -> str:
        if job.status == "running":
            return STILL.format(label=label(job), output=job.report())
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
    pi.register_tool(job_output, description=TOOL_OUTPUT)
    pi.register_tool(job_stop, description=TOOL_STOP)

    @pi.register_command("jobs")
    def show_jobs(args: str, ctx: CommandContext) -> None:
        """List the background jobs of this session, those that run first"""
        lines = []
        for job in sorted(jobs, key=lambda one: one.status != "running"):
            state = "running" if job.status == "running" else HOW[job.how].lower()
            lines.append(f"{label(job)} · {state} · exit code {job.code}")
            if text := job.report().strip():
                lines.append(f"  {text.splitlines()[-1]}")
        ctx.ui.notify("\n".join(lines) or "This session has no background jobs.")

    def statuses(ctx: ExtensionContext) -> None:
        running = [job for job in jobs if job.status == "running"]
        ctx.ui.set_status(
            NAME,
            f"{len(running)} background job{'s' if len(running) != 1 else ''} running"
            if running
            else None,
        )

    @pi.on("tool_execution_end")
    def refresh(event: Any, ctx: ExtensionContext) -> None:
        statuses(ctx)

    @pi.on("message_end")
    def counted(event: Any, ctx: ExtensionContext) -> None:
        """The status line follows the end of a job, which comes as a message."""
        message = event["message"]
        if message["role"] == "custom" and message.get("customType") == NAME:
            statuses(ctx)

    @pi.on("session_start")
    def begin(event: SessionStartEvent, ctx: Any) -> None:
        statuses(ctx)

    @pi.on("session_shutdown")
    async def finish(event: SessionShutdownEvent, ctx: Any) -> None:
        """Stop every job that still runs, with all that it started."""
        if watcher:
            watcher.cancel()
        running = [job for job in jobs if job.status == "running"]
        for job in running:
            job.stop.set()
        if running:
            await asyncio.wait([job.work for job in running if job.work])
        for job in running:
            # Not with tell_of: the session is closing, and the model is not asked again.
            show(job, "stopped")
