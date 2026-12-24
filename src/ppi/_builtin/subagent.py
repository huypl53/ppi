"""Hands tasks to sub-agents, which work in child sessions."""

import asyncio
import itertools
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

from ppi import (
    AgentEvent,
    AgentSession,
    AssistantMessage,
    CommandContext,
    ExtensionAPI,
    ExtensionContext,
    Model,
    PpiError,
    SessionStartEvent,
    ThinkingLevel,
    ToolContext,
    ToolResult,
    UserInterface,
    read_front_matter,
    truncate_output,
)

NAME = "subagent"
"""Of the tool, and of the entry that is saved when a sub-agent starts."""

MAX_RUNNING = 4

NEVER = ("todo", NAME)
"""Tools that no sub-agent gets."""

MAX_CAUSE = 2000
"""An error of an extension can hold all that it worked on."""

MAX_DESCRIPTION = 1024
"""The model gets the descriptions with every request."""

TOOL = f"""\
Hand a task to a sub-agent. It works in a context of its own and returns only its final \
answer. It does not know this conversation, so say everything it needs in the task. \
Several calls in one reply run at the same time, up to {MAX_RUNNING}.

Agents:
"""

ROLE = """\
You are a sub-agent: another agent gave you this task, and gets nothing but your last \
message. Put the whole result there, with the paths of the files it is about. Nobody \
answers questions."""


@dataclass(frozen=True)
class Agent:
    name: str
    description: str
    instructions: str = ""
    tools: Sequence[str] | None = None
    """None for all that the parent has."""
    model: str | None = None
    thinking: ThinkingLevel | None = None
    path: Path | None = None


GENERAL = Agent(
    "general", "for any task of several steps, such as a search through many files"
)


def read_agent(path: Path) -> Agent:
    """Raises a PpiError that names the file and the cause."""
    names = ("name", "description", "tools", "model", "thinking")
    fields, instructions = read_front_matter(path, names)

    def refuse(cause: str) -> PpiError:
        return PpiError(f"Could not use {path}: {cause}.")

    def text(field: str) -> str | None:
        value = fields.get(field, "")
        if not isinstance(value, str):
            raise refuse(f'its {field} is not a text. Put it in quotes: "..."')
        return " ".join(value.split()) or None

    name = text("name") or path.stem
    if not re.fullmatch(r"[\w.-]{1,64}", name):
        raise refuse(
            f"the name {name[:80]!r} is not possible. Use up to 64 letters, digits, "
            "dashes, dots and underscores"
        )
    description = text("description")
    if not description:
        raise refuse("it has no description. Say there when to use the agent")
    if len(description) > MAX_DESCRIPTION:
        raise refuse(f"its description has more than {MAX_DESCRIPTION} characters")
    tools = fields.get("tools", [])
    if isinstance(tools, str):
        tools = [tool.strip() for tool in tools.split(",") if tool.strip()]
    if not isinstance(tools, list) or ("tools" in fields and not tools):
        # Never all tools: the file was meant to say which ones.
        raise refuse(
            "its tools are not a list of names. Write for example: tools: read, bash. "
            "Without that line, the agent has all tools"
        )
    chosen = text("thinking")
    levels: tuple[ThinkingLevel, ...] = get_args(ThinkingLevel)
    thinking = next((level for level in levels if level == chosen), None)
    if chosen and not thinking:
        raise refuse(
            f"its thinking is {chosen[:80]!r}. Choose from: {', '.join(levels)}"
        )
    return Agent(
        name, description, instructions, tools or None, text("model"), thinking, path
    )


def read_agents(folder: Path, problems: list[str]) -> dict[str, Agent]:
    """Those of one directory. What cannot be used is added to the problems."""
    try:
        paths = sorted(folder.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return {}
    except OSError as error:
        problems.append(f"Could not look into {folder}: {error.strerror}.")
        return {}
    found: dict[str, Agent] = {}
    for path in paths:
        if path.suffix != ".md" or path.name.startswith("."):
            continue
        try:
            agent = read_agent(path)
        except PpiError as error:
            problems.append(str(error))
            continue
        if other := found.get(agent.name):
            problems.append(
                f"Could not use {path}: {other.path} has the same name, {agent.name}."
            )
            continue
        found[agent.name] = agent
    return found


def cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


def printable(text: str) -> str:
    """What a model or a file name says can hold anything, also what controls the terminal."""
    return "".join(c if c.isprintable() else ascii(c)[1:-1] for c in text)


def line(text: str, limit: int) -> str:
    return cut(printable(" ".join(text.split())), limit)


class Voice(UserInterface):
    """The user of the parent, who is told which sub-agent speaks."""

    def __init__(self, user: UserInterface, label: str) -> None:
        self._user = user
        self._prefix = f"[sub-agent {label}] "

    def notify(
        self, message: str, type: Literal["info", "warning", "error"] = "info"
    ) -> None:
        self._user.notify(self._prefix + message, type)

    async def select(self, title: str, options: Sequence[str]) -> str | None:
        return await self._user.select(self._prefix + title, options)

    async def confirm(self, title: str, message: str = "") -> bool | None:
        return await self._user.confirm(self._prefix + title, message)

    async def input(self, title: str, placeholder: str = "") -> str | None:
        return await self._user.input(self._prefix + title, placeholder)


def activity(event: AgentEvent) -> str | None:
    """What a sub-agent does from now on."""
    if event["type"] == "turn_start":
        return "thinking"
    if event["type"] == "tool_execution_start":
        first = next(iter(event["args"].values()), "")
        return f"{event['toolName']} {first}"
    if event["type"] == "auto_retry_start":
        return f"trying again after: {event['errorMessage']}"
    if event["type"] == "compaction_start":
        return "summarizing the older part of its conversation"
    return None


def cause_of(error: BaseException) -> str:
    if isinstance(error, asyncio.CancelledError):
        return "It was interrupted."
    return cut(str(error) or type(error).__name__, MAX_CAUSE)


def outcome(
    work: asyncio.Task[None],
    child: AgentSession | None,
    answer: AssistantMessage | None,
) -> tuple[str, str]:
    """How a sub-agent ended, and its answer or the cause."""
    if work.cancelled():
        return "aborted", cause_of(asyncio.CancelledError())
    if error := work.exception():
        return "error", cause_of(error)
    if not answer:
        return "error", "An extension took care of the task, so there is no answer."
    if answer["stopReason"] == "aborted":
        return "aborted", "An extension stopped it."
    if answer["stopReason"] == "error":
        return "error", cut(
            answer.get("errorMessage", "The request failed."), MAX_CAUSE
        )
    text = "".join(b["text"] for b in answer["content"] if b["type"] == "text")
    where = "The session is not saved."
    if child and child.session_file:
        where = f"The whole answer is the last message in {child.session_file}"
    text = truncate_output(text, where) if text.strip() else "(no text)"
    if answer["stopReason"] == "length":
        text += "\n\n[Cut off: the model reached its output limit.]"
    return "done", text


def folder_of(session: Path) -> Path:
    """Where the sub-agents of a session are saved."""
    folder = session.with_suffix("")
    return folder if folder != session else session.with_name(f"{session.name}-agents")


def describe(data: dict[str, Any], status: str, details: dict[str, Any]) -> str:
    """The lines of `/agents` about one sub-agent."""
    parts = [f"{data.get('agent')} #{data.get('number')}", status]
    if model := details.get("model"):
        parts.append(model)
    if milliseconds := details.get("durationMs"):
        parts.append(f"{milliseconds / 1000:.1f} s")
    if usage := details.get("usage"):
        parts.append(f"{usage['totalTokens']:,} tokens")
        if cost := usage["cost"]["total"]:
            parts.append(f"${cost:.4f}")
    lines = [" · ".join(parts)]
    if isinstance(task := data.get("task"), str):
        lines.append(f"  {line(task, 100)}")
    if isinstance(error := data.get("error"), str):
        lines.append(f"  {line(error, 200)}")
    else:
        lines.append(f"  {data.get('file') or '(not saved)'}")
    return "\n".join(lines)


def extension(pi: ExtensionAPI) -> None:
    agents = {GENERAL.name: GENERAL}
    slots = asyncio.Semaphore(MAX_RUNNING)
    numbers = itertools.count(1)
    unpriced: set[str] = set()
    """The models that the user was told of."""
    ended: dict[str, dict[str, Any] | None] = {}
    """The details of those of this process, by ID, or None while one runs.

    The results of a reply are only saved once all of its sub-agents have ended.
    """

    def warn(ctx: ExtensionContext, text: str) -> None:
        if ctx.has_ui:
            ctx.ui.notify(text, "warning")
        else:
            logging.getLogger(__name__).warning(text)

    def warn_about_price(model: Model, ctx: ExtensionContext) -> None:
        """The user is told about the model of the parent anyway."""
        name = f"{model.provider}/{model.id}"
        ours = f"{ctx.model.provider}/{ctx.model.id}"
        if model.cost is None and name != ours and name not in unpriced:
            unpriced.add(name)
            warn(
                ctx,
                f"The prices of {printable(name)} are not known, so the cost of its "
                "sub-agents is missing in the total. Set them in ~/.ppi/settings.json.",
            )

    async def subagent(agent: str, task: str, ctx: ToolContext) -> ToolResult:
        if not (chosen := agents.get(agent)):
            raise ValueError(f"No agent {agent!r}. Choose from: {', '.join(agents)}")
        if not task.strip():
            raise ValueError("The task is empty. Say what the sub-agent has to do.")
        child: AgentSession | None = None
        answer: AssistantMessage | None = None
        id_ = file = None
        label = ""
        has_begun = False
        missing: list[str] = []
        began = time.perf_counter()

        def follow(event: AgentEvent) -> None:
            nonlocal answer
            if text := activity(event):
                ctx.progress(f"{label} {line(text, 200)}")
            if event["type"] == "message_end":
                if event["message"]["role"] == "assistant":
                    answer = event["message"]

        async def delegate() -> None:
            nonlocal child, answer, id_, file, label, began, has_begun
            async with slots:
                began = time.perf_counter()
                tools = [tool for tool in pi.get_active_tools() if tool not in NEVER]
                if (wanted := chosen.tools) is not None:
                    missing[:] = [tool for tool in wanted if tool not in tools]
                    if len(missing) == len(wanted):
                        raise PpiError(
                            f"None of its tools is active here: {', '.join(missing)}. "
                            f"{chosen.path} can name these: {', '.join(tools)}."
                        )
                    tools = [tool for tool in tools if tool in wanted]
                number = next(numbers)
                label = f"#{number}"
                # The user sees the same number in the dialogs and in `/agents`.
                ctx.progress(f"{label} starting")
                started = {
                    "agent": chosen.name,
                    "number": number,
                    "task": cut(task, 100),
                }
                about = line(task, 40).replace('"', "'")
                user = Voice(ctx.ui, f'{chosen.name} {label} "{about}"')
                has_begun = True
                try:
                    child = await pi.create_child_session(
                        session_dir=ctx.session.file and folder_of(ctx.session.file),
                        model=chosen.model,
                        thinking_level=chosen.thinking,
                        tools=tools,
                        append_system_prompt=f"{ROLE}\n\n{chosen.instructions}".rstrip(),
                        ui=user if ctx.has_ui else None,
                    )
                except (Exception, asyncio.CancelledError) as error:
                    # Its extensions may have done something already, and no other file
                    # tells of it.
                    failed = {"id": None, "file": None, "error": cause_of(error)}
                    pi.append_entry(NAME, {**started, **failed})
                    raise
                async with child:
                    # Nothing may come before this entry: it leads to the file, also if
                    # ppi is killed now.
                    id_ = str(child.header["id"])
                    file = child.session_file and str(child.session_file)
                    pi.append_entry(NAME, {**started, "id": id_, "file": file})
                    ended[id_] = None
                    child.subscribe(follow)
                    # One of its extensions may have started a run.
                    await child.wait_for_idle()
                    # An extension can take care of the task, and that is no answer to it.
                    answer = None
                    # With the space, a slash calls no command, skill or template.
                    await child.prompt(f" {task}" if task.startswith("/") else task)

        work = asyncio.create_task(delegate())
        stop = asyncio.create_task(ctx.signal.wait())
        try:
            await asyncio.wait([work, stop], return_when=asyncio.FIRST_COMPLETED)
            # At once, or it could send another request. It takes note of the end itself.
            work.cancel()
            await asyncio.wait([work])
        finally:
            stop.cancel()
            # Again, if this is given up: then the child session must hurry.
            work.cancel()
            if id_:
                ended.pop(id_, None)
            # Here and not in the result, which is lost if this is given up, or if ppi is
            # killed while other sub-agents of the same reply still run.
            if child and child.usage["totalTokens"]:
                pi.append_usage(
                    {
                        "kind": NAME,
                        "provider": child.model.provider,
                        "model": child.model.id,
                        "usage": child.usage,
                    }
                )
                warn_about_price(child.model, ctx)
        status, text = outcome(work, child, answer)
        details: dict[str, Any] = {"agent": chosen.name, "status": status}
        if child and id_:
            details |= {
                "id": id_,
                "file": file,
                "model": f"{child.model.provider}/{child.model.id}",
                "usage": child.usage,
                "durationMs": round((time.perf_counter() - began) * 1000),
            }
            ended[id_] = details
        if status != "done" and child:
            text = (
                f"The sub-agent failed. {text}\nWhat it has changed until then stays."
            )
        elif status != "done":
            text = f"The sub-agent did not start. {text}"
            if has_begun:
                text += "\nWhat its extensions have changed until then stays."
            if chosen.model:
                text += f"\n{chosen.path} asks for the model {chosen.model}."
        elif missing:
            text += f"\n\n[It did not have these tools: {', '.join(missing)}]"
        return {
            "content": [{"type": "text", "text": text}],
            "details": details,
            "isError": status != "done",
        }

    def register() -> None:
        listed = "\n".join(
            f"- {one.name}: {one.description}" for one in agents.values()
        )
        pi.register_tool(subagent, description=TOOL + listed)

    # Already now, so that an extension can turn it off in its `session_start`.
    register()

    @pi.on("session_start")
    def start(event: SessionStartEvent, ctx: ExtensionContext) -> None:
        nonlocal numbers
        problems: list[str] = []
        own = Path.home() / ".ppi" / "agents"
        theirs = Path(ctx.cwd) / ".ppi" / "agents"
        agents.update(read_agents(own, problems))
        # They are the same if ppi runs in the home directory.
        if ctx.is_project_trusted and theirs.resolve() != own.resolve():
            agents.update(read_agents(theirs, problems))
        register()
        used = [data.get("number") for data in started_in(ctx)]
        last = max((number for number in used if isinstance(number, int)), default=0)
        numbers = itertools.count(last + 1)
        if problems:
            warn(ctx, "\n".join(printable(problem) for problem in problems))

    def started_in(ctx: ExtensionContext) -> list[dict[str, Any]]:
        return [
            entry["data"]
            for entry in ctx.session.get_branch()
            if entry["type"] == "custom"
            and entry["customType"] == NAME
            and isinstance(entry.get("data"), dict)
        ]

    @pi.register_command("agents")
    def show_agents(args: str, ctx: CommandContext) -> None:
        """List the sub-agents of this session with their files"""
        results = {
            details["id"]: details
            for entry in ctx.session.get_branch()
            if entry["type"] == "message"
            and entry["message"].get("toolName") == NAME
            and isinstance(details := entry["message"].get("details"), dict)
            and "id" in details
        }
        lines = []
        for data in started_in(ctx):
            id_ = data.get("id")
            details = ended.get(id_) or results.get(id_) or {}
            status = "running" if id_ in ended else "stopped without a result"
            if "error" in data:
                status = "did not start"
            lines.append(describe(data, details.get("status", status), details))
        ctx.ui.notify("\n".join(lines) or "This session has no sub-agents.")
