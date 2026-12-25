"""Commands that run in the background as jobs, while the conversation goes on.

`bash` gets one more input for it. There is no tool of its own that takes a command, so
that a permission gate for `bash` sees them all.
"""

import asyncio
import os
import shutil
import tempfile
from dataclasses import dataclass

from ppi import (
    ExtensionAPI,
    ExtensionContext,
    MessageEnd,
    NewCustomMessage,
    SessionShutdownEvent,
    SessionStartEvent,
    SettingsError,
    ToolContext,
    ToolOutput,
    UserInterface,
    create_bash_tool,
)

SETTING = "backgroundJobs"
MAX_JOBS = 4

MAX_LINES = 2000
MAX_BYTES = 50 * 1024
"""How much of the output the model gets, as from `bash`."""

SCRIPT = """\
code=$("$0" -c "$1" 9>&1 >"$2" 2>&1; echo $?)
trap "" TERM
kill 0
exit "$code"
"""
"""Runs the command $1 with the shell $0, and writes its output to the file $2.

`$(...)` waits until nobody has descriptor 9 open any more. So the job lasts as long as
what the command has left in the background, which would otherwise outlive the session.
What has closed the descriptor is ended with the job.
"""

DESCRIPTION = """\
 With background, the command runs on as a job while you work, and this returns at once \
with its number. When the job ends, a message brings you its exit code and its output, so \
do not wait or ask for it. See the output so far with job_output, and end it with \
job_stop. At most {limit} jobs run at once, and all are stopped when the session ends."""

NOTE = "[Automatic message from the background extension, not from the user]"


@dataclass(eq=False)
class Job:
    number: int
    command: str
    log: str
    state: str = "is running"
    output: str = ""
    """Once it has ended. Until then it is only in the log."""
    work: asyncio.Task[None] | None = None
    stopped: str = ""
    """The state that it gets because somebody stops it."""
    is_told: bool = False
    """Whether the model knows how it ended."""

    @property
    def is_running(self) -> bool:
        return self.state == "is running"

    @property
    def title(self) -> str:
        command = " ".join(self.command.split())
        command = f"{command[:79]}…" if len(command) > 80 else command
        return f"Background job {self.number} {self.state}: {command}"

    def describe(self) -> str:
        output = read_end(self.log)[0] if self.is_running else self.output
        return f"{self.title}\n\n{output or '(no output)'}"


def extension(pi: ExtensionAPI) -> None:
    limit = pi.get_settings().get(SETTING, MAX_JOBS)
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise SettingsError(
            f'"{SETTING}" in the settings must be a whole number from 1 on, not '
            f"{limit!r}."
        )
    jobs: list[Job] = []
    bash = create_bash_tool()
    bash.parameters["properties"]["background"] = {
        "type": "boolean",
        "description": "Run the command in the background (optional)",
    }

    async def run_bash(arguments: dict[str, object], ctx: ToolContext) -> ToolOutput:
        if not arguments.get("background"):
            return await bash.execute(arguments, ctx)
        timeout = arguments.get("timeout")
        assert timeout is None or isinstance(timeout, int | float)
        if timeout is not None and not timeout > 0:
            raise ValueError("Invalid timeout: must be more than 0 seconds")
        if sum(job.is_running for job in jobs) >= limit:
            raise ValueError(
                f'{limit} background jobs run already, which is the limit of "{SETTING}" '
                "in the settings. Wait until one ends, or stop one with job_stop."
            )
        # Only the owner can read it.
        descriptor, log = tempfile.mkstemp(prefix="ppi-job-", suffix=".log")
        os.close(descriptor)
        job = Job(len(jobs) + 1, str(arguments["command"]), log)
        jobs.append(job)
        job.work = asyncio.create_task(run(job, ctx.cwd, timeout, ctx.ui))
        show_status(ctx.ui)
        return f"Started background job {job.number}. A message tells you when it ends."

    pi.register_tool(
        run_bash,
        name="bash",
        description=bash.description + DESCRIPTION.format(limit=limit),
        parameters=bash.parameters,
        prompt_snippet=bash.prompt_snippet,
    )

    async def run(
        job: Job,
        cwd: str,
        timeout: float | None,  # noqa: ASYNC109, the model sets it
        ui: UserInterface,
    ) -> None:
        shell = shutil.which("/bin/bash") or shutil.which("bash") or "sh"
        args = ["-c", SCRIPT, shell, job.command, job.log]
        errors = ""
        try:
            result = await pi.exec(shell, args, cwd=cwd, timeout=timeout)
        except asyncio.CancelledError:
            state = job.stopped or "was stopped"
        else:
            errors = result.stderr
            if result.killed:
                state = f"timed out after {timeout} seconds"
            elif result.code:
                state = f"failed with exit code {result.code}"
            else:
                state = "ended with exit code 0"
        output, is_whole = read_end(job.log)
        if is_whole:
            os.unlink(job.log)
        # Without any output, they can say why the command did not even start.
        job.state, job.output = state, output or errors
        show_status(ui)
        if not job.stopped:
            ui.notify(job.title)
            pi.send_message(message(job), trigger_turn=True)

    def message(job: Job) -> NewCustomMessage:
        return {
            "customType": pi.name,
            "content": f"{NOTE}\n{job.describe()}",
            # The user sees the title, because the output can be long.
            "display": False,
            "details": {"job": job.number},
        }

    def show_status(ui: UserInterface) -> None:
        count = sum(job.is_running for job in jobs)
        text = f"{count} background job{'s' if count > 1 else ''}" if count else None
        ui.set_status("background", text)

    def find(number: int) -> Job:
        if not 1 <= number <= len(jobs):
            raise ValueError(
                f"There is no background job {number}. The numbers begin at 1 again "
                "when a session is continued or reloaded, which has no jobs yet."
            )
        return jobs[number - 1]

    async def job_output(number: int) -> str:
        """Show whether a background job still runs, and the end of its output so far."""
        return find(number).describe()

    async def job_stop(number: int) -> str:
        """Stop a background job with all that it started, and show its output."""
        job = find(number)
        await stop(job, "was stopped")
        job.is_told = True
        return job.describe()

    def has_bash() -> bool:
        return any(
            tool.name == "bash" and tool.extension == pi.name
            for tool in pi.get_all_tools()
        )

    @pi.register_command("jobs")
    def _(_: str, ctx: ExtensionContext) -> None:
        """List the background jobs of this session"""
        lines = []
        for job in jobs:
            lines.append(job.title)
            lines += [f"  {line}" for line in job.describe().splitlines()[-1:]]
        if not lines and not has_bash():
            lines = [
                "There are no background jobs, because bash is that of another "
                "extension, or --tools or --no-tools leaves it out."
            ]
        ctx.ui.notify("\n".join(lines) or "There are no background jobs.")

    @pi.on("session_start")
    def _(_: SessionStartEvent, __: ExtensionContext) -> None:
        if has_bash():
            pi.register_tool(job_output)
            pi.register_tool(job_stop)

    @pi.on("message_end")
    def _(event: MessageEnd, _: ExtensionContext) -> None:
        match event["message"]:
            case {"customType": pi.name, "details": {"job": int(number)}}:
                jobs[number - 1].is_told = True

    @pi.on("session_shutdown")
    async def _(event: SessionShutdownEvent, ctx: ExtensionContext) -> None:
        why = "was reloaded" if event["reason"] == "reload" else "ended"
        state = f"was stopped, because the session {why}"
        await asyncio.gather(*(stop(job, state) for job in jobs if job.is_running))
        # What still waits there would be lost.
        pi.clear_queue()
        for job in jobs:
            if not job.is_told:
                pi.send_message(message(job), trigger_turn=False)
                ctx.ui.notify(job.title, "warning")


async def stop(job: Job, state: str) -> None:
    """End it with all that it started, unless it is over, and wait until that is done."""
    if job.work and not job.work.done():
        if not job.stopped:
            job.stopped = state
            job.work.cancel()
        # Cancelling it again would cut short how it ends its processes.
        await asyncio.wait([job.work])


def read_end(log: str) -> tuple[str, bool]:
    """The end of what a job has written, and whether that is all of it."""
    try:
        with open(log, "rb") as file:
            size = file.seek(0, os.SEEK_END)
            file.seek(max(size - MAX_BYTES, 0))
            text = file.read(MAX_BYTES).decode("utf-8", "replace")
    except OSError as error:
        return f"(Could not read the output: {error.strerror})", False
    lines = text.splitlines(keepends=True)
    if size <= MAX_BYTES and len(lines) <= MAX_LINES:
        return text, True
    if size > MAX_BYTES:
        # The first one is cut, but it can be all there is.
        lines = lines[1:] or lines
    end = "".join(lines[-MAX_LINES:]).rstrip("\n")
    return f"{end}\n\n[Only the end is shown. Full output: {log}]", False
