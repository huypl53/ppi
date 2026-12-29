"""Hands tasks to sub-agents, which work in child sessions."""

import asyncio
import inspect
import itertools
import logging
import re
import time
from collections.abc import Callable, Coroutine, Mapping, Sequence
from contextlib import nullcontext, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

from pydantic import Field

from ppi import (
    AgentEvent,
    AgentMessage,
    AgentSession,
    AssistantMessage,
    CommandContext,
    ExtensionAPI,
    ExtensionContext,
    InterruptEvent,
    MessageEnd,
    Model,
    ModelNotFoundError,
    ModelRegistry,
    NewCustomMessage,
    PpiError,
    SessionClosedError,
    SessionShutdownEvent,
    SessionStartEvent,
    SettingsError,
    ThinkingLevel,
    ToolContext,
    ToolResult,
    Usage,
    UserInterface,
    read_front_matter,
    truncate_output,
)

NAME = "subagent"
"""Of the tool, and of the entry that is saved when a sub-agent starts."""

MAX_RUNNING = 4

STOP = "subagent_stop"

MAX_IDLE = 8
"""How many of those that have ended stay open for follow-ups."""

SETTING = "backgroundAgents"

FOLLOW_UPS = "subagentFollowUps"

NEVER = ("todo", NAME, STOP)
"""Tools that no sub-agent gets."""

IMAGE_MODEL = "imageModel"
"""The key of an agent file, and of what `create_child_session` passes on, for how a
sub-agent reads images. `builtin:presets` reads it there."""

MAIN = "main"
"""The `imageModel` that lets the model of the sub-agent read images itself."""

PRESETS = "builtin:presets"

LOOK = "look"
"""The tool that asks a separate image model, which `builtin:presets` offers."""

IMAGE_MODELS = f'"{MAIN}" or provider/model'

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

BACKGROUND = """\
Return at once with the number of the sub-agent, and let it run while you work. When it \
ends, a message brings you its answer, so do not wait or ask for it. End it early with \
subagent_stop."""

FOLLOW_UP_TO = """\
The number of a sub-agent that has ended, to go on with it: it still knows all that it \
did, and gets the task as the next message. Without this, a new one starts, which knows \
nothing of that."""

START_NEW = "A call without follow_up_to starts a new one."

NOT_DONE = "Only one that has done its first task can be, and this one has not."
STOPPED = "It was stopped, so it is closed."
USED_UP = "It is used up."
UNUSED = f"It is closed, because only {MAX_IDLE} stay open after their work."
WENT_ON = "It is closed, because one of its extensions went on without a task."
"""Why there is no follow-up to a sub-agent."""

NOTE = "[Automatic message from the subagent extension, not from the user]"

LEAVE_SECONDS = 1.5
"""How long all in the background may take to stop. A handler has two seconds."""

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
    background: bool = False
    """Whether it always runs there."""
    follow_ups: int | None = None
    """How many it can have. None for the number in the settings."""
    image_model: str | None = None
    """`MAIN`, or provider/model behind `look`. None: as the conversation reads images."""


GENERAL = Agent(
    "general", "for any task of several steps, such as a search through many files"
)


def read_agent(path: Path) -> Agent:
    """Raises a PpiError that names the file and the cause."""
    names = (
        *("name", "description", "tools", "model", "thinking", "background"),
        "followUps",
        IMAGE_MODEL,
    )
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
    background = fields.get("background", False)
    if not isinstance(background, bool):
        raise refuse("its background is not true or false")
    follow_ups = None
    if "followUps" in fields:
        follow_ups = fields["followUps"]
        if isinstance(follow_ups, bool) or not isinstance(follow_ups, int):
            raise refuse("its followUps is not a whole number from 0")
    image_model = text(IMAGE_MODEL)
    if image_model is not None and image_model != MAIN and not _is_model(image_model):
        raise refuse(
            f'its {IMAGE_MODEL} is {image_model[:80]!r}. It is {IMAGE_MODELS}: "{MAIN}" '
            "for a model that reads images itself, or provider/model for a second one "
            "behind look"
        )
    return Agent(
        name,
        description,
        instructions,
        tools or None,
        text("model"),
        thinking,
        path,
        background,
        follow_ups,
        image_model,
    )


def _is_model(value: str) -> bool:
    """Whether it has the form provider/model."""
    provider, _, model = value.partition("/")
    return bool(provider.strip() and model.strip())


def check_images(agent: Agent, models: ModelRegistry) -> str | None:
    """Why its `imageModel` cannot be used, as far as the models tell now.

    The files are read at the start and at `/reload`, when every provider is known, so
    a model that is unknown or does not read images is found here. The rest is only
    known when the sub-agent starts, in `check_images_now`.
    """
    if agent.image_model is None:
        return None

    def found(name: str, what: str) -> Model | str:
        try:
            return models.find(name)
        except ModelNotFoundError as error:
            return f"its {what} cannot be used: {error}"

    if agent.image_model == MAIN:
        if agent.model is None:
            return None
        model = found(agent.model, "model")
        if isinstance(model, str):
            return model
        if "image" not in model.input:
            return (
                f'its {IMAGE_MODEL} is "{MAIN}", but its model {agent.model} does not '
                'read images. Add "input": ["text", "image"] to its entry in '
                f"providers.{model.provider}.models, choose a model that does, or name "
                "the image model as provider/model"
            )
        return None
    reader = found(agent.image_model, IMAGE_MODEL)
    if isinstance(reader, str):
        return reader
    if "image" not in reader.input:
        return (
            f"its {IMAGE_MODEL} {agent.image_model} does not read images. Add "
            '"input": ["text", "image"] to its entry in '
            f"providers.{reader.provider}.models, or choose a model that does"
        )
    return None


def check_images_now(
    agent: Agent, ctx: ExtensionContext, tools: Sequence[str]
) -> str | None:
    """Why the sub-agent cannot read images as its file says, checked when it starts.

    `tools` are those of the sub-agent. What is only known now: the model of the
    conversation, when the file names none, and whether `look` is there.
    """
    if agent.image_model == MAIN and "read" not in tools:
        return (
            f'its {IMAGE_MODEL} is "{MAIN}", so the sub-agent needs the tool read, which '
            "is not in its tools or not active in the conversation"
        )
    if agent.image_model == MAIN and agent.model is None:
        model = f"{ctx.model.provider}/{ctx.model.id}"
        found = ctx.models.find(model)
        if "image" not in found.input:
            return (
                f'its {IMAGE_MODEL} is "{MAIN}", but {model}, the model of the '
                'conversation, does not read images. Add "input": ["text", "image"] to '
                f"its entry in providers.{found.provider}.models, or name a model in "
                "the file"
            )
    if agent.image_model not in (None, MAIN) and LOOK not in tools:
        return (
            f"its {IMAGE_MODEL} is {agent.image_model}, so the sub-agent needs the tool "
            f"{LOOK}, which the conversation does not have here. Turn builtin:presets on "
            "with a preset that has a separate imageModel, and leave look to the "
            "conversation and in tools"
        )
    return None


def read_agents(
    folder: Path, models: ModelRegistry, problems: list[str]
) -> dict[str, Agent]:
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
            if cause := check_images(agent, models):
                raise PpiError(f"Could not use {path}: {cause}.")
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
        self.speak(user, label)

    def speak(self, user: UserInterface, label: str) -> None:
        """For the next task. Dialogs of the last one may close with its run."""
        self._user = user
        self._prefix = f"[sub-agent {label}] "
        self.has_user = user.has_user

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


def is_good(answer: AssistantMessage | None) -> bool:
    return answer is not None and answer["stopReason"] not in ("aborted", "error")


def refusal(messages: Sequence[AgentMessage]) -> str:
    """Why the last call of an aborted run was blocked, if so: such as by the loop guard."""
    for message in reversed(messages[:-1]):
        if message["role"] == "assistant":
            break
        # A call that has run has a duration.
        if message["role"] != "toolResult" or "durationMs" in message:
            continue
        text = "".join(b["text"] for b in message["content"] if b["type"] == "text")
        # That is a call beside it, which the end of the run has stopped.
        if text != "Operation aborted":
            return f" Its last call was blocked: {cut(text, MAX_CAUSE)}"
    return ""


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
        why = refusal(child.messages) if child else ""
        return "aborted", f"An extension stopped it.{why}"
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


class NoFollowUpError(PpiError):
    """The sub-agent does not get the follow-up. Nothing was sent."""


@dataclass(eq=False)
class SubAgent:
    """One that has started, and can get follow-ups while it is open."""

    number: int
    agent: Agent
    limit: int
    """How many follow-ups it can have."""
    child: AgentSession
    voice: Voice
    turn: asyncio.Lock = field(default_factory=asyncio.Lock)
    """Held by the follow-up that it works on."""
    calls: int = 1
    """How many it works for, or wait for their turn. It is idle without any."""
    is_working: bool = True
    follow_ups: int = 0
    """How many the model has answered."""
    milliseconds: int = 0
    counted: Usage | None = None
    """What of its usage is in the total of the parent."""

    @property
    def id(self) -> str:
        return str(self.child.header["id"])

    @property
    def file(self) -> str | None:
        return str(self.child.session_file) if self.child.session_file else None

    @property
    def rest(self) -> str:
        """What the model reads about follow-ups after the answer."""
        if left := self.limit - self.follow_ups:
            many = "s" if left > 1 else ""
            return f"\n\n[sub-agent #{self.number}, {left} follow-up{many} left]"
        if self.limit:
            return f"\n\n[sub-agent #{self.number} is used up. {START_NEW}]"
        return ""

    def take_usage(self) -> Usage:
        """What it has used since the last call of this."""
        now, before = self.child.usage, self.counted
        self.counted = now
        if not before:
            return now
        cost, paid = now["cost"], before["cost"]
        return {
            "input": now["input"] - before["input"],
            "output": now["output"] - before["output"],
            "cacheRead": now["cacheRead"] - before["cacheRead"],
            "cacheWrite": now["cacheWrite"] - before["cacheWrite"],
            "totalTokens": now["totalTokens"] - before["totalTokens"],
            "cost": {
                "input": cost["input"] - paid["input"],
                "output": cost["output"] - paid["output"],
                "cacheRead": cost["cacheRead"] - paid["cacheRead"],
                "cacheWrite": cost["cacheWrite"] - paid["cacheWrite"],
                "total": cost["total"] - paid["total"],
            },
        }


@dataclass(eq=False)
class Background:
    """A sub-agent that the model does not wait for."""

    number: int
    agent: str
    task: str
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    why: str = ""
    """How it ended, if somebody has stopped it."""
    work: asyncio.Task[None] | None = None
    result: ToolResult | None = None
    is_told: bool = False
    """Whether the model knows how it ended."""

    @property
    def is_running(self) -> bool:
        return bool(self.work and not self.work.done())

    @property
    def details(self) -> dict[str, Any]:
        found = self.result.get("details") if self.result else None
        return found if isinstance(found, dict) else {}

    @property
    def title(self) -> str:
        ways = {"done": "has finished", "error": "has failed"}
        how = ways.get(self.details.get("status", ""), self.why or "was stopped")
        return f"Sub-agent #{self.number} ({self.agent}) {how}: {line(self.task, 80)}"

    def describe(self) -> str:
        content = self.result["content"] if self.result else []
        text = "".join(block["text"] for block in content if block["type"] == "text")
        return f"{self.title}\n\n{text or 'What it has changed until then stays.'}"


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
    if count := details.get("followUps"):
        parts.append(f"{count} follow-up{'s' if count > 1 else ''}")
    lines = [" · ".join(parts)]
    if isinstance(task := data.get("task"), str):
        lines.append(f"  {line(task, 100)}")
    if isinstance(error := data.get("error"), str):
        lines.append(f"  {line(error, 200)}")
    else:
        lines.append(f"  {data.get('file') or '(not saved)'}")
    return "\n".join(lines)


def extension(pi: ExtensionAPI) -> None:
    has_background = pi.get_settings().get(SETTING, True)
    if not isinstance(has_background, bool):
        raise SettingsError(
            f'"{SETTING}" in the settings must be true or false, not {has_background!r}.'
        )
    follow_ups = pi.get_settings().get(FOLLOW_UPS, 3)
    if (
        isinstance(follow_ups, bool)
        or not isinstance(follow_ups, int)
        or follow_ups < 0
    ):
        raise SettingsError(
            f'"{FOLLOW_UPS}" in the settings must be a whole number from 0, not '
            f"{follow_ups!r}."
        )
    in_background: dict[int, Background] = {}
    """The last work of each there, by its number, in this process."""
    kept: dict[int, SubAgent] = {}
    """Those that can get follow-ups, by number. The one unused for longest is first."""
    closed: dict[int, str] = {}
    """Why the others of this process can get none."""
    lasting: UserInterface | None = None
    """Dialogs of a tool close with the run, but these stay open until the session ends."""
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

    def choose(agent: str) -> Agent:
        if not (chosen := agents.get(agent)):
            raise ValueError(f"No agent {agent!r}. Choose from: {', '.join(agents)}")
        return chosen

    def limit_of(agent: Agent) -> int:
        return follow_ups if agent.follow_ups is None else agent.follow_ups

    def new_number() -> int:
        number = next(numbers)
        closed[number] = NOT_DONE
        return number

    def runs_in_background(number: int) -> bool:
        """Also while its answer is on the way to the model."""
        one = in_background.get(number)
        return bool(one and not one.is_told)

    def find(number: int, agent: str, ctx: ToolContext) -> SubAgent:
        """The sub-agent for a follow-up. Raises an error if it cannot get one."""
        if runs_in_background(number):
            raise NoFollowUpError(
                f"Sub-agent #{number} still runs in the background. A message brings "
                "you its answer. Ask it after that."
            )
        if not (sub := kept.get(number)):
            raise no_follow_up(number, ctx)
        if agent != sub.agent.name:
            raise NoFollowUpError(
                f"Sub-agent #{number} is of the agent {sub.agent.name!r}, not "
                f"{agent!r}. Pass that name to go on with it."
            )
        return sub

    def no_follow_up(number: int, ctx: ToolContext) -> NoFollowUpError:
        why = closed.get(number)
        if not why and any(data.get("number") == number for data in started_in(ctx)):
            why = "All of them were closed when the session was continued or reloaded."
        others = [f"#{one}" for one in sorted(kept) if not runs_in_background(one)]
        return NoFollowUpError(
            f"Sub-agent #{number} cannot be continued. "
            f"{why or 'This session has none with that number.'} "
            f"Those that can be: {', '.join(others) or 'none'}. {START_NEW}"
        )

    def check(sub: SubAgent, ctx: ToolContext) -> None:
        """Raises a NoFollowUpError if it must not work any more."""
        if sub.number not in kept:
            raise no_follow_up(sub.number, ctx)
        try:
            pi.check_child_session(sub.child)
        except PpiError as error:
            raise NoFollowUpError(
                f"Sub-agent #{sub.number} cannot be continued. {error} {START_NEW}"
            ) from None

    async def subagent(
        agent: str,
        task: str,
        ctx: ToolContext,
        background: Annotated[bool, Field(description=BACKGROUND)] = False,  # noqa: FBT002, the model gives it by name
        follow_up_to: Annotated[int | None, Field(description=FOLLOW_UP_TO)] = None,
    ) -> ToolResult:
        sub = None if follow_up_to is None else find(follow_up_to, agent, ctx)
        chosen = sub.agent if sub else choose(agent)
        if not task.strip():
            raise ValueError("The task is empty. Say what the sub-agent has to do.")
        if sub:
            # Already now, so that it stays open while this waits.
            sub.calls += 1
        if not (has_background and (background or chosen.background)):
            return await work_on(
                chosen, task, ctx, ctx.signal.wait(), ctx.ui, ctx.progress, sub, None
            )
        one = Background(sub.number if sub else new_number(), chosen.name, task)
        in_background[one.number] = one
        one.work = asyncio.create_task(run(one, chosen, sub, ctx))
        one.work.add_done_callback(lambda _: show_status(ctx.ui))
        show_status(ctx.ui)
        did = "Gave the follow-up to" if sub else "Started"
        text = (
            f"{did} sub-agent #{one.number} in the background. A message brings you "
            "its answer when it ends."
        )
        return {
            "content": [{"type": "text", "text": text}],
            "details": {"agent": one.agent, "number": one.number},
        }

    async def run(
        one: Background, chosen: Agent, sub: SubAgent | None, ctx: ToolContext
    ) -> None:
        try:
            one.result = await work_on(
                chosen,
                one.task,
                ctx,
                one.stop.wait(),
                lasting or ctx.ui,
                lambda _: None,
                sub,
                one.number,
            )
        # Nobody waits for this, so it must not get lost.
        except Exception as error:  # noqa: BLE001
            one.result = {
                "content": [{"type": "text", "text": cause_of(error)}],
                "details": {"agent": one.agent, "status": "error"},
            }
        if not one.why:
            ctx.ui.notify(one.title)
            # If the session is closing, `session_shutdown` tells of it.
            with suppress(SessionClosedError):
                pi.send_message(message(one), trigger_turn=True)

    def message(one: Background) -> NewCustomMessage:
        return {
            "customType": pi.name,
            "content": f"{NOTE}\n{one.describe()}",
            # The user sees the title, because the answer can be long.
            "display": False,
            "details": {**one.details, "number": one.number},
        }

    def show_status(ui: UserInterface) -> None:
        count = sum(one.is_running for one in in_background.values())
        text = f"{count} background sub-agent{'s' if count > 1 else ''}"
        ui.set_status(NAME, text if count else None)

    async def subagent_stop(number: int) -> ToolResult:
        """Stop a sub-agent in the background, by the number that subagent returned."""
        if not (one := in_background.get(number)):
            raise ValueError(
                f"There is no sub-agent #{number} in the background. All of them ended "
                "with the session if it was continued or reloaded since."
            )
        if one.is_running:
            await stop([one], "was stopped")
        one.is_told = True
        return {
            "content": [{"type": "text", "text": one.describe()}],
            "details": {**one.details, "number": one.number},
        }

    async def stop_all(
        why: str, ctx: ExtensionContext, seconds: float | None = None
    ) -> None:
        """Without a turn of the model, which would go on although the user stopped it."""
        running = [one for one in in_background.values() if one.is_running]
        await stop(running, why, seconds)
        for one in running:
            tell_later(one, ctx)

    def tell_later(one: Background, ctx: ExtensionContext) -> None:
        if not one.is_told:
            one.is_told = True
            pi.send_message(message(one), trigger_turn=False)
            ctx.ui.notify(one.title, "warning")

    def forget(sub: SubAgent, why: str) -> None:
        """No more follow-ups. Whoever calls this closes it."""
        kept.pop(sub.number, None)
        closed[sub.number] = why

    def count(sub: SubAgent, ctx: ToolContext) -> None:
        usage = sub.take_usage()
        if usage["totalTokens"]:
            model = sub.child.model
            pi.append_usage(
                {
                    "kind": NAME,
                    "provider": model.provider,
                    "model": model.id,
                    "usage": usage,
                }
            )
            warn_about_price(model, ctx)

    async def end(sub: SubAgent, ctx: ToolContext) -> None:
        """Close one that no call uses."""
        try:
            await sub.child.close()
        except Exception as error:  # noqa: BLE001, it is not a failure of another one
            warn(ctx, f"Sub-agent #{sub.number} did not end well: {cause_of(error)}")
        # The session of the parent can be over by now.
        with suppress(SessionClosedError):
            count(sub, ctx)

    async def end_unused(ctx: ToolContext) -> None:
        while len(idle := [sub for sub in kept.values() if not sub.calls]) > MAX_IDLE:
            forget(idle[0], UNUSED)
            await end(idle[0], ctx)

    async def create(
        chosen: Agent,
        voice: Voice,
        tools: Sequence[str],
        started: Mapping[str, object],
        ctx: ToolContext,
    ) -> AgentSession:
        try:
            child = await pi.create_child_session(
                session_dir=ctx.session.file and folder_of(ctx.session.file),
                model=chosen.model,
                thinking_level=chosen.thinking,
                tools=tools,
                append_system_prompt=f"{ROLE}\n\n{chosen.instructions}".rstrip(),
                ui=voice,
                options={IMAGE_MODEL: chosen.image_model}
                if chosen.image_model
                else None,
            )
            if chosen.image_model and PRESETS not in child.extensions:
                await child.close()
                raise PpiError(
                    f"Could not use {chosen.path}: its {IMAGE_MODEL} needs {PRESETS}, "
                    f'which is not on. Add "{PRESETS}" to extensions in the settings.'
                )
            return child
        except (Exception, asyncio.CancelledError) as error:
            # Its extensions may have done something already, and no other file
            # tells of it.
            failed = {"id": None, "file": None, "error": cause_of(error)}
            pi.append_entry(NAME, {**started, **failed})
            raise

    def watch(sub: SubAgent, ctx: ToolContext) -> None:
        """Close it if one of its extensions starts a run while it has no task.

        That would have no place, and nobody has checked what is still allowed.
        """
        ending: list[asyncio.Task[None]] = []

        def follow(event: AgentEvent) -> None:
            if event["type"] == "agent_start" and not sub.is_working:
                if sub.number in kept:
                    forget(sub, WENT_ON)
                    ending.append(asyncio.create_task(end(sub, ctx)))

        sub.child.subscribe(follow)

    async def work_on(
        chosen: Agent,
        task: str,
        ctx: ToolContext,
        stopping: Coroutine[Any, Any, object],
        ui: UserInterface,
        show: Callable[[str], None],
        sub: SubAgent | None,
        number: int | None,
    ) -> ToolResult:
        """`sub` is the one that gets this as a follow-up.

        `number` is for one in the background. The others get theirs when they start.
        """
        is_follow_up = sub is not None
        is_background = number is not None
        answer: AssistantMessage | None = None
        label = ""
        has_begun = False
        is_answered = False
        missing: list[str] = []
        began = time.perf_counter()

        def follow(event: AgentEvent) -> None:
            nonlocal answer, is_answered
            if text := activity(event):
                show(f"{label} {line(text, 200)}")
            if event["type"] == "message_end":
                if event["message"]["role"] == "assistant":
                    answer = event["message"]
                    is_answered = is_answered or is_good(answer)

        async def delegate() -> None:
            nonlocal sub, answer, is_answered, label, began, has_begun, number
            # First the turn: one that waits for it must not take a place from others.
            async with sub.turn if sub else nullcontext(), slots:
                began = time.perf_counter()
                tools: list[str] = []
                if not sub:
                    tools = [
                        tool for tool in pi.get_active_tools() if tool not in NEVER
                    ]
                    if (wanted := chosen.tools) is not None:
                        missing[:] = [tool for tool in wanted if tool not in tools]
                        if len(missing) == len(wanted):
                            raise PpiError(
                                f"None of its tools is active here: {', '.join(missing)}. "
                                f"{chosen.path} can name these: {', '.join(tools)}."
                            )
                        tools = [tool for tool in tools if tool in wanted]
                    if cause := check_images_now(chosen, ctx, tools):
                        raise PpiError(f"Could not use {chosen.path}: {cause}.")
                number = sub.number if sub else number or new_number()
                label = f"#{number}"
                # The user sees the same number in the dialogs and in `/agents`.
                show(f"{label} starting")
                about = line(task, 40).replace('"', "'")
                name = f'{chosen.name} {label} "{about}"'
                started = {
                    "agent": chosen.name,
                    "number": number,
                    "task": cut(task, 100),
                }
                if sub:
                    sub.voice.speak(ui, name)
                else:
                    has_begun = True
                    voice = Voice(ui, name)
                    child = await create(chosen, voice, tools, started, ctx)
                    sub = SubAgent(number, chosen, limit_of(chosen), child, voice)
                    watch(sub, ctx)
                child = sub.child
                sub.is_working = True
                stop_following = child.subscribe(follow)
                try:
                    if not is_follow_up:
                        # Nothing may come before this entry: it leads to the file, also
                        # if ppi is killed now.
                        pi.append_entry(
                            NAME, {**started, "id": sub.id, "file": sub.file}
                        )
                        ended[sub.id] = None
                    # One of its extensions may have started a run.
                    await child.wait_for_idle()
                    if is_follow_up:
                        # At the last moment: the user can restrict it while this waits.
                        check(sub, ctx)
                        has_begun = True
                        ended[sub.id] = None
                    # An extension can take care of the task, and that is no answer to it.
                    answer, is_answered = None, False
                    # With the space, a slash calls no command, skill or template.
                    await child.prompt(f" {task}" if task.startswith("/") else task)
                    if not is_follow_up and is_good(answer):
                        kept[number] = sub
                finally:
                    stop_following()
                    sub.is_working = False
                    if has_begun and is_follow_up and is_answered:
                        sub.follow_ups += 1
                    if number in kept:
                        # Now it is the last one used.
                        kept[number] = kept.pop(number)
                        if sub.follow_ups >= sub.limit:
                            forget(sub, USED_UP)
                    if number not in kept:
                        await child.close()

        work = asyncio.create_task(delegate())
        stop = asyncio.create_task(stopping)
        try:
            await asyncio.wait([work, stop], return_when=asyncio.FIRST_COMPLETED)
            if not work.done() and sub and has_begun:
                forget(sub, STOPPED)
            # At once, or it could send another request. It takes note of the end itself.
            work.cancel()
            await asyncio.wait([work])
        finally:
            stop.cancel()
            # Again, if this is given up: then the child session must hurry.
            work.cancel()
            if sub:
                sub.calls -= 1
                if has_begun:
                    ended.pop(sub.id, None)
                # Here and not in the result, which is lost if this is given up, or if ppi
                # is killed while other sub-agents of the same reply still run.
                count(sub, ctx)
            await end_unused(ctx)
        error = None if work.cancelled() else work.exception()
        if isinstance(error, NoFollowUpError):
            raise error
        status, text = outcome(work, sub.child if sub else None, answer)
        if is_background and not has_begun and not is_follow_up:
            # For `/agents`, and so that its number is not used again.
            began_not = {"agent": chosen.name, "number": number, "task": cut(task, 100)}
            pi.append_entry(
                NAME, {**began_not, "id": None, "file": None, "error": text}
            )
        details: dict[str, Any] = {"agent": chosen.name, "status": status}
        if sub and has_begun:
            sub.milliseconds += round((time.perf_counter() - began) * 1000)
            model = sub.child.model
            # The totals of all its tasks.
            details |= {
                "id": sub.id,
                "file": sub.file,
                "model": f"{model.provider}/{model.id}",
                "usage": sub.child.usage,
                "durationMs": sub.milliseconds,
            }
            if sub.follow_ups:
                details["followUps"] = sub.follow_ups
            ended[sub.id] = details
        if status == "done":
            if missing:
                text += f"\n\n[It did not have these tools: {', '.join(missing)}]"
            if sub:
                text += sub.rest
        elif sub and has_begun:
            text = (
                f"The sub-agent failed. {text}\nWhat it has changed until then stays."
            )
            if sub.number in kept:
                # The model can ask it again.
                text += sub.rest
        elif sub:
            text = f"The follow-up did not start. {text}"
        else:
            text = f"The sub-agent did not start. {text}"
            if has_begun:
                text += "\nWhat its extensions have changed until then stays."
            if chosen.model:
                text += f"\n{chosen.path} asks for the model {chosen.model}."
        return {
            "content": [{"type": "text", "text": text}],
            "details": details,
            "isError": status != "done",
        }

    signature = inspect.signature(subagent)

    def register() -> None:
        listed = "\n".join(
            f"- {one.name}: {one.description}"
            + (" (always in the background)" * (one.background and has_background))
            for one in agents.values()
        )
        offered = {
            "background": has_background,
            "follow_up_to": any(limit_of(one) for one in agents.values()),
        }
        # The model is not told of an input that it cannot use.
        vars(subagent)["__signature__"] = signature.replace(
            parameters=[
                parameter
                for name, parameter in signature.parameters.items()
                if offered.get(name, True)
            ]
        )
        pi.register_tool(subagent, name=NAME, description=TOOL + listed)

    # Already now, so that an extension can turn it off in its `session_start`.
    register()

    @pi.on("session_start")
    def start(event: SessionStartEvent, ctx: ExtensionContext) -> None:
        nonlocal numbers, lasting
        lasting = ctx.ui
        problems: list[str] = []
        own = Path.home() / ".ppi" / "agents"
        theirs = Path(ctx.cwd) / ".ppi" / "agents"
        agents.update(read_agents(own, ctx.models, problems))
        # They are the same if ppi runs in the home directory.
        if ctx.is_project_trusted and theirs.resolve() != own.resolve():
            agents.update(read_agents(theirs, ctx.models, problems))
        register()
        is_ours = any(
            tool.name == NAME and tool.extension == pi.name
            for tool in pi.get_all_tools()
        )
        if has_background and is_ours and NAME in pi.get_active_tools():
            pi.register_tool(subagent_stop)
        used = [data.get("number") for data in started_in(ctx)]
        last = max((number for number in used if isinstance(number, int)), default=0)
        numbers = itertools.count(last + 1)
        if problems:
            warn(ctx, "\n".join(printable(problem) for problem in problems))

    @pi.on("message_end")
    def told(event: MessageEnd, ctx: ExtensionContext) -> None:
        match event["message"]:
            case {"customType": pi.name, "details": {"number": int(number)}}:
                in_background[number].is_told = True

    @pi.on("interrupt")
    async def interrupted(event: InterruptEvent, ctx: ExtensionContext) -> None:
        await stop_all("was stopped by the user", ctx)

    @pi.on("session_shutdown")
    async def finish(event: SessionShutdownEvent, ctx: ExtensionContext) -> None:
        why = "was reloaded" if event["reason"] == "reload" else "ended"
        await stop_all(f"was stopped, because the session {why}", ctx, LEAVE_SECONDS)
        # What still waits there would be lost.
        pi.clear_queue()
        for one in in_background.values():
            tell_later(one, ctx)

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
            if (
                entry["type"] == "message"
                and entry["message"].get("toolName") in (NAME, STOP)
                and isinstance(details := entry["message"].get("details"), dict)
                and "id" in details
            )
            or (
                entry["type"] == "custom_message"
                and entry["customType"] == pi.name
                and isinstance(details := entry.get("details"), dict)
                and "id" in details
            )
        }
        lines = []
        for data in started_in(ctx):
            id_ = data.get("id")
            details = ended.get(id_) or results.get(id_) or {}
            status = details.get("status", "stopped without a result")
            if id_ in ended and ended[id_] is None:
                status = "running"
            elif "error" in data:
                status = "did not start"
            lines.append(describe(data, status, details))
        known = {data.get("number") for data in started_in(ctx)}
        for one in in_background.values():
            if one.number not in known:
                data = {"agent": one.agent, "number": one.number, "task": one.task}
                lines.append(describe(data, "waiting for another to end", {}))
        ctx.ui.notify("\n".join(lines) or "This session has no sub-agents.")


async def stop(
    several: Sequence[Background], why: str, seconds: float | None = None
) -> None:
    """End them with the commands that they run, and wait for that."""
    for one in several:
        one.why = one.why or why
        one.stop.set()
    works = [one.work for one in several if one.work]
    if works:
        _, late = await asyncio.wait(works, timeout=seconds)
        for work in late:
            # Its child session must hurry now.
            work.cancel()
        if late:
            await asyncio.wait(late, timeout=0.2)
