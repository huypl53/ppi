import argparse
import asyncio
import errno
import io
import json
import os
import re
import select
import signal
import sys
import time
import traceback
from collections import Counter
from collections.abc import Callable, Coroutine, Mapping
from contextlib import suppress
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, TextIO, get_args

from ppi import (
    AgentEvent,
    AgentSession,
    AssistantMessage,
    ExtensionError,
    FlagInfo,
    Model,
    NoticeType,
    PpiError,
    ProjectInfo,
    ResourceKind,
    SessionInfo,
    SettingsError,
    ThinkingLevel,
    Usage,
    UserInterface,
    create_agent_session,
    fork_session,
    import_session,
    latest_session,
    list_sessions,
    load_project_trust,
    save_project_trust,
    session_info,
)
from ppi_launcher._managed import installed_packages

if TYPE_CHECKING:
    from ppi.interactive import Dialogs, Terminal

STUCK_SECONDS = 1.0
"""How long the event loop may not answer after a second signal before we are killed."""

LISTED_FILES = 10
"""How many files of a project are named, so that the question fits in a small window."""

PIPED_SECONDS = 2.0
"""How long the end of the piped input may take before we say what we wait for."""

MAX_PIPED = 10_000_000
"""In bytes. No model can read that much."""

_FLAG = "flag "
"""What the names of extension flags begin with among the arguments."""

# The last end, because the text of a skill can have one in it.
_SKILL = re.compile(
    r'<skill name="([^"\n]+)" location="[^"\n]+">\n.*\n</skill>(?:\n\n(.+))?',
    re.DOTALL,
)
_CONTROL = re.compile(
    r"\x1b\[[0-9;:]*m|"
    r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028-\u202e\u2066-\u2069]"
)
_UNFINISHED = re.compile(r"(?:\x1b(?:\[[0-9;:]*)?|\r)\Z")
"""What the next part of a text may still make a colour or the end of a line."""
_INVISIBLE = re.compile(
    "[\u00ad\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b\u2060-\u2065\u206a-\u206f"
    "\u3164\ufe00-\ufe0d\ufeff\uffa0\ufff0-\ufffb\U0001d173-\U0001d17a\U000e0000-\U000e0fff]"
)
"""What nobody can see. Not the joiners and the emoji style, which text needs."""


def main() -> int:
    if signal.getsignal(signal.SIGINT) == signal.default_int_handler:
        # Until there is something to save, Ctrl-C ends us without a traceback.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    parser = argparse.ArgumentParser(
        prog="ppi",
        description="A small coding agent for the terminal.",
        epilog="`ppi install`, `ppi list`, `ppi update` and `ppi remove` manage packages. "
        "See `ppi install --help`.",
        # Otherwise a flag of an extension could count as the start of one of ours.
        allow_abbrev=False,
        add_help=False,
    )
    parser.add_argument(
        "-h", "--help", action="store_true", help="show this help message and exit"
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('ppi-agent')}"
    )
    parser.add_argument(
        "-p", "--print", action="store_true", help="answer the prompt and exit"
    )
    sessions = parser.add_mutually_exclusive_group()
    sessions.add_argument(
        "--no-session", action="store_true", help="do not save the conversation"
    )
    sessions.add_argument(
        *("-c", "--continue"),
        dest="latest",
        action="store_true",
        help="continue the latest session of this directory, or start a new one",
    )
    sessions.add_argument(
        *("-r", "--resume"),
        action="store_true",
        help="choose a session of this directory to continue",
    )
    sessions.add_argument(
        "--session",
        metavar="PATH|ID",
        type=_not_empty,
        help="continue this session, where the start of an ID is enough",
    )
    sessions.add_argument(
        "--fork",
        metavar="PATH|ID",
        type=_not_empty,
        help="choose a message of this session, and go on in a new one from before it, "
        "or copy the whole session",
    )
    sessions.add_argument(
        "--import",
        dest="source",
        metavar="PATH",
        type=_not_empty,
        help="copy a session of pi, and continue the copy",
    )
    parser.add_argument("-n", "--name", help="name the session, to find it later")
    parser.add_argument(
        "--model",
        metavar="PROVIDER/MODEL",
        help="use this model instead of the default from ~/.ppi/settings.json",
    )
    parser.add_argument(
        "--usage", action="store_true", help="show the tokens and cost on stderr"
    )
    parser.add_argument(
        *("-e", "--extension"),
        action="append",
        default=[],
        dest="extensions",
        metavar="FILE",
        help="load an extension from a Python file, or turn on a built-in one with "
        "builtin:NAME (can be repeated)",
    )
    parser.add_argument(
        *("-a", "--approve"),
        action="store_true",
        help="load the extensions, settings, skills and prompt templates of this "
        "project, for this run only",
    )
    parser.add_argument(
        "--mode",
        choices=["text", "json"],
        help="json answers the prompt like -p, and writes the events as JSON lines",
    )
    tools = parser.add_mutually_exclusive_group()
    tools.add_argument(
        *("-t", "--tools"),
        metavar="NAMES",
        type=_names,
        help="allow only these tools, separated by commas",
    )
    tools.add_argument(
        *("-nt", "--no-tools"),
        dest="tools",
        action="store_const",
        const=[],
        help="allow no tools",
    )
    parser.add_argument(
        "--thinking",
        choices=get_args(ThinkingLevel),
        help="how much the model is asked to think",
    )
    parser.add_argument(
        "--append-system-prompt",
        action="append",
        default=[],
        metavar="TEXT",
        help="add text to the system prompt (can be repeated)",
    )
    parser.add_argument("prompt", nargs="?")
    # A character that stdout cannot show must not end the run and lose the answer.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")
    args, unknown = parser.parse_known_args()
    if args.help:
        work = _help(parser, _reserve_stdout(), args.extensions, args.approve)
        asyncio.run(_answer_and_exit(work))
    # Only the extensions can tell what is a flag, its value or the prompt.
    is_known = not (unknown and _may_have_flags(args))
    if is_known:
        args = parser.parse_args()
    interactive = not args.print and args.mode != "json"
    piped = ""
    if not interactive and not (args.resume or args.fork):
        # Those ask something, and stdin has the answer.
        try:
            piped = _piped()
        except PpiError as error:
            _report(str(error))
            return 1
    if is_known:
        _checked_prompt(parser, args, piped)
    if interactive and not _has_terminal():
        parser.error(
            "a conversation needs a terminal for its input and output. Without one, "
            'ask a single question: ppi -p "..."'
        )
    answer = _reserve_stdout()
    terminal = None
    try:
        source = _session(args)
        if interactive and answer:
            # Here, because `ppi -p` does not need it and should start fast.
            from ppi.interactive import Terminal

            terminal = Terminal(answer)
    except PpiError as error:
        _report(str(error))
        return 1
    except BrokenPipeError:
        # Nobody can read what there is to choose from.
        return 1
    asyncio.run(
        _answer_and_exit(
            _print_answer(
                parser,
                answer,
                terminal,
                piped=piped,
                source=source,
                name=args.name,
                model=args.model,
                persist=not args.no_session,
                show_usage=args.usage,
                extensions=args.extensions,
                approve=args.approve,
                as_json=args.mode == "json",
                tools=args.tools,
                thinking_level=args.thinking,
                append_system_prompt="\n\n".join(
                    filter(None, args.append_system_prompt)
                ),
            )
        )
    )


def _may_have_flags(args: argparse.Namespace) -> bool:
    """Whether an extension may know an option that we do not."""
    # The sessions of these can be of another directory, with extensions of its own.
    if args.extensions or args.session or args.source or installed_packages():
        return True
    folders = (Path.home(), Path.cwd())
    # The settings can turn on built-in extensions.
    return any(
        os.path.lexists(folder / ".ppi" / name)
        for folder in folders
        for name in ("extensions", "settings.json")
    )


def _piped() -> str:
    """What was piped to us, to its end, as in pi."""
    # It is None if it was closed.
    if not sys.stdin or sys.stdin.isatty():
        return ""
    data = bytearray()
    deadline = time.monotonic() + PIPED_SECONDS
    is_told = False
    try:
        while len(data) <= MAX_PIPED:
            left = None if is_told else max(0.0, deadline - time.monotonic())
            if not select.select([0], [], [], left)[0] or left == 0:
                is_told = True
                _report(
                    "Waiting for the end of the input that is piped to ppi. If there is "
                    "none, start ppi with < /dev/null."
                )
                continue
            part = os.read(0, 65536)
            if not part:
                break
            data += part
    except OSError as error:
        # Under nohup it is only open for writing.
        if error.errno != errno.EBADF:
            raise PpiError(f"Could not read stdin: {error.strerror}.") from error
    if len(data) > MAX_PIPED:
        raise PpiError(
            f"The piped input is larger than {MAX_PIPED // 1_000_000} MB. Save it in a "
            "file, and name that in the prompt."
        )
    return data.decode(errors="replace").removeprefix("\ufeff").strip()


def _checked_prompt(
    parser: argparse.ArgumentParser, args: argparse.Namespace, piped: str
) -> str | None:
    """The prompt, or None for a conversation. Exits if it does not fit the options."""
    if not args.print and args.mode != "json":
        if args.prompt is not None:
            parser.error("-p and a prompt must be given together")
        return None
    if not (args.prompt or piped):
        option = "-p" if args.print else "--mode json"
        how = "as an argument or piped to ppi"
        if args.resume or args.fork:
            how = "as an argument, because stdin is for your choice"
        parser.error(f"{option} needs a prompt, {how}")
    if not args.prompt:
        return piped
    # As in pi. But a file or a web page must not run a command of an extension.
    start = "\n" if piped.startswith("/") else ""
    return f"{start}{piped}{args.prompt}"


def _add_flags(parser: argparse.ArgumentParser, flags: list[FlagInfo]) -> None:
    """Make the flags of extensions options like our own."""
    group = parser.add_argument_group("flags of extensions")
    for flag in flags:
        about = flag.description or f"from {flag.extension}"
        try:
            option = group.add_argument(
                f"--{flag.name}",
                dest=f"{_FLAG}{flag.name}",
                default=argparse.SUPPRESS,
                action="store_true" if flag.type is bool else "store",
                help=printable(about).replace("%", "%%"),
            )
        except argparse.ArgumentError:
            _report(
                f'Warning: the flag --{flag.name} of the extension "{flag.extension}" '
                "cannot be used, because ppi has an option with that name."
            )
        else:
            option.metavar = "VALUE"


async def _help(
    parser: argparse.ArgumentParser,
    answer: TextIO | None,
    extensions: list[str],
    approve: bool,
) -> int:
    def show(flags: list[FlagInfo]) -> NoReturn:
        _add_flags(parser, flags)
        _write(answer, parser.format_help())
        raise SystemExit(0)

    # The help must also work with settings that are damaged.
    for settings in (None, {}):
        try:
            # Never created, because it is only for the flags.
            await create_agent_session(
                settings=settings,
                persist=False,
                extensions=extensions,
                on_extension_error=lambda error: _report(str(error)),
                flags=show,
                discover=True,
                trust_project=approve or partial(_choose_trust, None, set()),
                packages=installed_packages(),
            )
        except SettingsError as error:
            _report(str(error))
        except PpiError as error:
            _report(str(error))
            break
    _write(answer, parser.format_help())
    return 0


async def _choose_trust(
    dialogs: "Dialogs | None", approved: set[str], project: ProjectInfo
) -> bool:
    """Whether the user approves the project. Without a user, nobody is asked.

    `approved` remembers a yes for the next reload.
    """

    def tell(text: str) -> None:
        dialogs.notify(text, "warning") if dialogs else _report(text)

    path, files = _quoted(project.path, 400), _list_files(project)
    kinds = dict.fromkeys(resource.kind for resource in project.resources)
    decision = None
    try:
        decision = load_project_trust(project.path)
        if decision is None and project.path in approved:
            decision = True
    except PpiError as error:
        tell(str(error))
    how = "To be asked, start ppi in a terminal without a prompt."
    if decision is False:
        how = "To be asked again, remove the decision from ~/.ppi/trust.json."
    elif decision is None and dialogs:
        decision = await dialogs.confirm(
            "This project wants to load these files:",
            f"{files}\n"
            f"{' '.join(_about(kind)[1] for kind in kinds)} "
            "Read them first. The answer is remembered, also for later changes to the "
            "project and for the directories inside of it.\n"
            # Last, because this is what surely stays in view.
            f"Do you trust the project {path}?",
        )
        how = "ppi will ask again."
        if decision is not None:
            if decision:
                approved.add(project.path)
            try:
                save_project_trust(project.path, decision)
                how = "To be asked again, remove the decision from ~/.ppi/trust.json."
            except PpiError as error:
                tell(
                    f"{error} So the answer is not remembered, and ppi will ask again."
                )
    if decision is True:
        return True
    tell(
        f"The project {path} is not trusted, so ppi does not load:\n{files}\nUse --approve to load them for one run. {how}"
    )
    return False


def _about(kind: ResourceKind) -> tuple[str, str]:
    """Its files in words, and what the user should know about them before a yes."""
    # No default, so that the type check finds a kind that is missing here.
    match kind:
        case "settings":
            return (
                "settings",
                "Settings can choose where your messages and API keys go.",
            )
        case "extension":
            return (
                "extensions",
                "Extensions run with all the rights of your user account, and can import "
                "more files.",
            )
        case "skill":
            return (
                "skills",
                "Skills tell the model what to do and which programs to run.",
            )
        case "prompt":
            return (
                "prompt templates",
                "Prompt templates are sent when you use their command.",
            )
        case "agent":
            return (
                "agents",
                "Agents are instructions for sub-agents, and can choose their model.",
            )
        case "instructions":
            return (
                "instructions",
                "Instructions that are a link send another file to the model.",
            )


def _list_files(project: ProjectInfo) -> str:
    """The files, each on a line of its own, whatever a hostile project calls them."""
    lines = []
    for resource in project.resources[:LISTED_FILES]:
        path = resource.path
        name, target = os.path.relpath(path, project.path), os.path.realpath(path)
        if target == str(path):
            lines.append(f"  {_quoted(name, 76)}")
        else:
            lines.append(f"  {_quoted(name, 36)} -> {_quoted(target, 36)}")
    if hidden := Counter(item.kind for item in project.resources[LISTED_FILES:]):
        counts = ", ".join(f"{_about(kind)[0]}: {hidden[kind]}" for kind in hidden)
        lines.append(f"  and {hidden.total()} more ({counts})")
    return "\n".join(lines)


async def _answer_and_exit(work: Coroutine[None, None, int]) -> NoReturn:
    """Exit at once when the work is done, and not when its extensions let go of us.

    `asyncio.run` and Python would wait for their threads, and for tasks that swallow
    being cancelled.
    """
    status = 1
    try:
        status = await work
    except PpiError as error:
        _report(str(error))
    except SystemExit as error:
        # The options are wrong, or only the help was wanted.
        status = error.code if isinstance(error.code, int) else 1
    except BrokenPipeError:
        # The reader has gone.
        pass
    except Exception:  # noqa: BLE001, a bug, which Python would show like this
        traceback.print_exc()
    # The answer is flushed as it is printed.
    for stream in (sys.stdout, sys.stderr):
        with suppress(OSError, ValueError):
            stream.flush()
    os._exit(status)


def _has_terminal() -> bool:
    streams = (sys.stdin, sys.stdout)
    can_move_cursor = os.environ.get("TERM") != "dumb"
    return can_move_cursor and all(stream and stream.isatty() for stream in streams)


def _reserve_stdout() -> TextIO | None:
    """The stdout, for the answer alone. As in pi, all else that is printed goes to stderr.

    So does the output of other programs that an extension runs, unlike in pi.
    """
    for number, name in ((1, "stdout"), (2, "stderr")):
        if not getattr(sys, name):
            null = os.open(os.devnull, os.O_WRONLY)
            # Stays open when sys.stdout is replaced below.
            stream = open(null, "w", encoding="utf-8", closefd=False)
            setattr(sys, name, stream)
            # Otherwise the next file that is opened would get what programs print there.
            os.dup2(null, number)
            # It may be the same one, and then dup2 does not make programs inherit it.
            os.set_inheritable(number, True)
    answer = sys.stdout
    if isinstance(answer, io.TextIOWrapper):
        number = answer.fileno()
        answer = open(  # noqa: SIM115, open until the end
            os.dup(number), "w", encoding=answer.encoding, errors=answer.errors
        )
        os.dup2(sys.stderr.fileno(), number)
        sys.stdout = sys.stderr
    return answer


def _not_empty(value: str) -> str:
    # An empty variable in a script must not start a new session without a word.
    if not value:
        raise argparse.ArgumentTypeError("must not be empty")
    return value


def _names(value: str) -> list[str]:
    names = [name.strip() for name in value.split(",") if name.strip()]
    if not names:
        raise argparse.ArgumentTypeError("must name a tool. Use --no-tools for none")
    return names


def _session(args: argparse.Namespace) -> Path | Callable[[], Path] | None:
    """The session to continue, or how to copy it, or None for a new one."""
    if args.source is not None:
        return partial(import_session, args.source)
    if args.session is not None:
        return _find_session(args.session)
    if args.fork is not None:
        info = session_info(_find_session(args.fork))
        options = [_said(info, entry_id) for entry_id in info.user_messages]
        index = _choose("message", [*options, "(the whole session)"])
        return partial(fork_session, info.path, [*info.user_messages, None][index])
    if args.resume:
        found = list(list_sessions())
        if not found:
            raise PpiError("This directory has no session yet.")
        # The latest one last, where the user is looking.
        found.reverse()
        return found[_choose("session", [session_title(info) for info in found])].path
    if args.latest and (latest := latest_session()):
        return latest.path
    return None


def _find_session(name: str) -> Path:
    # As in pi. An ID has none of these.
    if "/" in name or name.endswith(".jsonl"):
        return Path(name)
    found = [info for info in list_sessions() if info.id.startswith(name)]
    found = [info for info in found if info.id == name] or found
    if len(found) > 1:
        paths = "\n".join(str(info.path) for info in found)
        raise PpiError(f"Several sessions have the ID {name}. Give a path:\n{paths}")
    if not found:
        raise PpiError(
            f"This directory has no session with the ID {name}. Use --resume to choose "
            "one, or give the path of a session of another directory."
        )
    return found[0].path


def session_title(info: SessionInfo) -> str:
    first = next(iter(info.user_messages), None)
    title = _said(info, first) if first else "(no messages)"
    if info.name:
        title = _one_line(info.name)
    time = info.modified.astimezone().strftime("%Y-%m-%d %H:%M")
    return f"{time}  {_one_line(info.id)[:8]}  {title}"


def _said(info: SessionInfo, entry_id: str) -> str:
    """The start of a message, with the extension if one sent it."""
    text = _one_line(info.user_messages[entry_id])
    extension = info.extensions.get(entry_id)
    return f"[{_one_line(extension)}] {text}" if extension else text


def _quoted(text: str, length: int) -> str:
    """A name with nothing hidden in it. If it is long, its middle is left out."""
    text = re.sub("[\u2800\ufe0e\ufe0f]", _escaped, repr(text))
    half = length // 2
    text = text if len(text) <= length else f"{text[:half]}…{text[1 - half :]}"
    return printable(text)


def _one_line(text: str) -> str:
    """A start of the text that cannot control the terminal, also if it was imported."""
    return printable(" ".join(as_typed(text)[:500].split())[:80])


def as_typed(text: str) -> str:
    """A message of the user, with the command of a skill instead of the whole skill."""
    if match := _SKILL.fullmatch(text):
        return " ".join(filter(None, (f"/skill:{match[1]}", match[2])))
    return text


def printable(text: str) -> str:
    """The text without anything that could control the terminal.

    Colours are dropped. All else becomes visible, also what would show the text in
    another order than it has, or not at all.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub(lambda match: "" if len(match[0]) > 1 else "?", text)
    return _INVISIBLE.sub(_escaped, text)


def _escaped(match: re.Match[str]) -> str:
    return match[0].encode("unicode_escape").decode()


def _report(text: str) -> None:
    """Show an error or a warning, which can quote a server or an imported file."""
    try:
        print(printable(text), file=sys.stderr)
    except OSError:
        # Nobody can read it, which must not end the run. Python would fail again when it
        # flushes stderr at exit.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stderr.fileno())


def _choose(what: str, options: list[str]) -> int:
    # On stderr, because stdout is for the answer.
    for number, option in enumerate(options, 1):
        print(f"{number:4}  {option}", file=sys.stderr)
    print(f"Number of the {what}: ", end="", file=sys.stderr, flush=True)
    try:
        # It is None if it was closed.
        chosen = int(sys.stdin.readline()) if sys.stdin else 0
    except (OSError, ValueError):
        chosen = 0
    if 1 <= chosen <= len(options):
        return chosen - 1
    raise PpiError(f"No {what} was chosen. Enter a number from 1 to {len(options)}.")


async def _print_answer(
    parser: argparse.ArgumentParser,
    answer: TextIO | None,
    terminal: "Terminal | None",
    *,
    piped: str,
    source: Path | Callable[[], Path] | None,
    name: str | None,
    model: str | None,
    persist: bool,
    show_usage: bool,
    extensions: list[str],
    approve: bool,
    as_json: bool,
    tools: list[str] | None,
    thinking_level: ThinkingLevel | None,
    append_system_prompt: str,
) -> int:
    # Dying at once would leave the shell commands of the agent running, and the end of
    # the conversation unsaved.
    received: list[int] = []
    unused: dict[Path, int] = {}
    """The copy that was made for this prompt, and its size before anybody used it."""
    dialogs = None
    if terminal:
        from ppi.interactive import Dialogs

        dialogs = Dialogs(terminal)
    loop, task = asyncio.get_running_loop(), asyncio.current_task()
    assert task

    def receive(number: int, _: object) -> None:
        if number == signal.SIGINT and dialogs and dialogs.is_just_dismissed:
            # One press too many must not end us.
            return
        received.append(number)
        # The event loop may be stuck, for example if nobody reads our output. A second
        # signal ends us then, unless the loop calls stop() in time.
        if len(received) > 1 and not signal.getitimer(signal.ITIMER_REAL)[0]:
            signal.setitimer(signal.ITIMER_REAL, STUCK_SECONDS)

    def discard() -> None:
        # It would be the latest session, and hold nothing that its source lacks.
        for copy, size in unused.items():
            with suppress(OSError):
                if copy.stat().st_size == size:
                    os.unlink(copy)

    def force(*_: object) -> None:
        discard()
        signal.signal(signal.SIGALRM, lambda *_: _die(received[0]))
        if terminal:
            # Nobody may read what it writes.
            signal.setitimer(signal.ITIMER_REAL, STUCK_SECONDS)
        try:
            if terminal:
                terminal.close()
        finally:
            _die(received[0])

    def stop() -> None:
        if not received:
            return
        signal.setitimer(signal.ITIMER_REAL, 0)
        if task.cancelling():
            # Not at once, because two cancels at the same time count as one.
            loop.call_soon(task.cancel)
        else:
            task.cancel()

    # Under nohup a signal is ignored, and has to stay so.
    numbers = [
        number
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
        if signal.getsignal(number) != signal.SIG_IGN
    ]
    signal.signal(signal.SIGALRM, force)
    for number in numbers:
        # This wakes the event loop up, and the other one also runs while it is stuck.
        loop.add_signal_handler(number, stop)
        signal.signal(number, receive)
    try:
        return await _run_prompt(
            parser,
            answer,
            dialogs,
            piped=piped,
            source=source,
            unused=unused,
            name=name,
            model=model,
            persist=persist,
            show_usage=show_usage,
            extensions=extensions,
            approve=approve,
            as_json=as_json,
            tools=tools,
            thinking_level=thinking_level,
            append_system_prompt=append_system_prompt,
        )
    except asyncio.CancelledError:
        if not received:
            raise
    finally:
        discard()
        if terminal:
            terminal.close()
        signal.setitimer(signal.ITIMER_REAL, 0)
        for number in numbers:
            loop.remove_signal_handler(number)
            signal.signal(number, signal.SIG_DFL)
    _die(received[0])


def _die(number: int) -> NoReturn:
    if number == signal.SIGINT:
        # As in pi. A shell script that runs us stops only if the signal ended us.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        signal.raise_signal(signal.SIGINT)
    os._exit(128 + number)


async def _run_prompt(
    parser: argparse.ArgumentParser,
    answer: TextIO | None,
    dialogs: "Dialogs | None",
    *,
    piped: str,
    source: Path | Callable[[], Path] | None,
    unused: dict[Path, int],
    name: str | None,
    model: str | None,
    persist: bool,
    show_usage: bool,
    extensions: list[str],
    approve: bool,
    as_json: bool,
    tools: list[str] | None,
    thinking_level: ThinkingLevel | None,
    append_system_prompt: str,
) -> int:
    unloaded: list[ExtensionError] = []
    failed_commands: list[ExtensionError] = []
    answers: list[AssistantMessage] = []

    is_started = False

    def report(error: ExtensionError) -> None:
        if error.event is None and is_started:
            # The reload fails with it, and the session does not go on without it.
            raise error
        _report(str(error))
        if error.event is None:
            unloaded.append(error)
        elif error.event.startswith("command /"):
            failed_commands.append(error)

    prompt: str | None = None

    def choose_flags(flags: list[FlagInfo]) -> dict[str, bool | str]:
        nonlocal prompt
        if unloaded:
            # That ends us anyway, and a flag may be missing only because of it.
            return {}
        _add_flags(parser, flags)
        args = parser.parse_args()
        prompt = _checked_prompt(parser, args, piped)
        return {
            name.removeprefix(_FLAG): value
            for name, value in vars(args).items()
            if name.startswith(_FLAG)
        }

    def note(event: AgentEvent) -> None:
        if event["type"] == "message_end":
            if event["message"]["role"] == "assistant":
                answers.append(event["message"])

    early: list[AgentEvent] | None = []
    """What happens before the session can tell its header, which comes first."""

    def write(event: AgentEvent) -> None:
        if early is None:
            _write_json(answer, _json_event(event))
        else:
            early.append(event)

    if isinstance(source, Path | None):
        session_file = source
    else:
        # Only now, because from here on a signal cannot leave the copy behind.
        session_file = source()
        unused[session_file] = session_file.stat().st_size
    create = partial(
        create_agent_session,
        persist=persist,
        extensions=extensions,
        on_extension_error=report,
        tools=tools,
        append_system_prompt=append_system_prompt,
        on_event=write if as_json else None,
        ui=dialogs or _Reports(),
        discover=True,
        trust_project=approve or partial(_choose_trust, dialogs, set()),
        packages=installed_packages(),
    )
    warned: set[str] = set()

    def warn(session: AgentSession) -> None:
        for warning in session.warnings:
            _report(f"Warning: {warning}")
        _warn_about_prices(session.model, warned)
        if session.lost_lines:
            _report(
                f"Warning: the last {session.lost_lines} line(s) of "
                f"{session.session_file} cannot be read. They stay there, but the "
                "conversation goes on without them."
            )

    def check_model(session: AgentSession, event: AgentEvent) -> None:
        # An extension can choose another one at any time. Not in the middle of an
        # answer, because the warning would be part of its text.
        if event["type"] == "message_end":
            _warn_about_prices(session.model, warned)

    def tell_usage(session: AgentSession) -> None:
        if show_usage:
            _report(_describe(session.usage, session.model.cost is not None))

    async def change(session_file: Path | None) -> AgentSession:
        """Leave the session for the one in the file, or for a new one."""
        nonlocal session
        old = session
        session = await create(session_file=session_file, replaces=old)
        tell_usage(old)
        warn(session)
        session.subscribe(partial(check_model, session))
        return session

    session = await create(
        model=model,
        session_file=session_file,
        thinking_level=thinking_level,
        flags=choose_flags,
    )
    try:
        is_started = True
        if unloaded:
            # As in pi. One of them may be the gate that the user relies on.
            return 1
        if name is not None:
            before = {copy: copy.stat().st_size for copy in unused}
            session.set_name(name)
            for copy, size in before.items():
                unused[copy] += copy.stat().st_size - size
        warn(session)
        if thinking_level and session.thinking_level != thinking_level:
            _report(
                f"Warning: {session.model.provider}/{session.model.id} does not have the "
                f"thinking level {thinking_level}, so it gets {session.thinking_level}."
            )
        if as_json:
            _write_json(answer, session.header)
            waiting, early = early, None
            for event in waiting or []:
                write(event)
        elif not dialogs:
            is_terminal = answer is not None and answer.isatty()
            text = _TerminalText() if is_terminal else None
            session.subscribe(partial(_print_event, answer, text))
        session.subscribe(note)
        session.subscribe(partial(check_model, session))
        if dialogs:
            from ppi.interactive import Conversation

            status = await Conversation(dialogs, session, change).run()
        else:
            # An extension may have started one of its own.
            await session.wait_for_idle()
            await session.prompt(prompt or "")
            # The prompt may have been a command, or an extension may have asked for a
            # compaction at the very end.
            await session.wait_for_idle()
        tell_usage(session)
        if dialogs:
            return status
    finally:
        await session.close()
    if failed_commands:
        return 1
    # There is none if an extension took care of the prompt.
    if answers:
        last = answers[-1]
        if last["stopReason"] in ("error", "aborted"):
            _report(last.get("errorMessage", ""))
            return 1
        if last["stopReason"] == "length":
            _report(
                "The answer was truncated: the model reached its output limit. Ask for "
                "a shorter one."
            )
            return 1
    return 0


class _Reports(UserInterface):
    """Shows on stderr what extensions report while nobody is there to answer."""

    has_user = False

    def notify(self, message: str, type: NoticeType = "info") -> None:
        _report(message)


class _TerminalText:
    """Makes the parts of an answer printable, also if one ends within an escape code."""

    def __init__(self) -> None:
        self._held = ""

    def add(self, delta: str) -> str:
        text = self._held + delta
        unfinished = _UNFINISHED.search(text)
        end = unfinished.start() if unfinished else len(text)
        self._held = text[end:]
        return printable(text[:end])

    def rest(self) -> str:
        rest, self._held = self._held, ""
        return printable(rest)


def _print_event(
    answer: TextIO | None, terminal: _TerminalText | None, event: AgentEvent
) -> None:
    if event["type"] == "message_update":
        update = event["assistantMessageEvent"]
        if update["type"] == "text_delta":
            delta = update["delta"]
            _write(answer, terminal.add(delta) if terminal else delta)
    elif event["type"] == "message_end":
        message = event["message"]
        if terminal:
            _write(answer, terminal.rest())
        if message["role"] == "assistant" and any(
            block["type"] == "text" and block["text"] for block in message["content"]
        ):
            _write(answer, "\n")
            if message["stopReason"] == "error":
                # It cannot be taken back, and that of a retry would seem to continue it.
                _report("The text above is incomplete, because the request failed.")
    elif event["type"] == "compaction_start":
        why = "" if event["reason"] == "manual" else "The conversation is long. "
        _report(f"{why}Summarizing the older part of the conversation.")
    elif event["type"] == "compaction_end":
        if "errorMessage" in event:
            _report(event["errorMessage"])
        elif event["willRetry"]:
            _report(
                "Sending the request again. The new answer replaces any incomplete one "
                "above."
            )
    elif event["type"] == "auto_retry_start":
        _report(
            f"Retrying in {event['delayMs'] / 1000:g} s ({event['attempt']} of "
            f"{event['maxAttempts']}): {event['errorMessage']}"
        )


def _json_event(event: AgentEvent) -> Mapping[str, object]:
    """As in pi, without the whole message so far, which would come with every delta."""
    if event["type"] != "message_update":
        return event
    return {
        "type": "message_update",
        "usage": event["message"]["usage"],
        "assistantMessageEvent": event["assistantMessageEvent"],
    }


def _write_json(answer: TextIO | None, value: Mapping[str, object]) -> None:
    # Only ASCII, so that it is JSON in any encoding of the terminal, and also
    # with half a surrogate pair.
    _write(answer, json.dumps(value, separators=(",", ":")) + "\n")


def _write(answer: TextIO | None, text: str) -> None:
    try:
        print(text, end="", file=answer, flush=True)
    except BrokenPipeError:
        raise
    except OSError as error:
        raise PpiError(f"Could not write to stdout: {error.strerror}.") from error


def _warn_about_prices(model: Model, warned: set[str]) -> None:
    name = f"{model.provider}/{model.id}"
    if model.cost is None and name not in warned:
        warned.add(name)
        window = ""
        if model.context_window is None:
            window = (
                " Its context window is not known either, so a long conversation is only "
                "compacted when the provider refuses it. Set the contextWindow of the "
                f"model in providers.{model.provider}.models there too."
            )
        _report(
            f"Warning: the prices of {name} are not known, so its "
            "cost is recorded as zero. Set them in ~/.ppi/settings.json, or in the "
            "extension that adds the provider." + window
        )


def _describe(usage: Usage, prices_known: bool) -> str:
    if not usage["totalTokens"]:
        return "Tokens and cost: unknown, because the provider did not report them."
    total = usage["cost"]["total"]
    if not prices_known:
        cost = "unknown"
    elif 0 < total < 0.0001:
        cost = "less than $0.0001"
    else:
        cost = f"${total:.4f}"
    read = usage["input"] + usage["cacheRead"] + usage["cacheWrite"]
    return (
        f"Tokens: {read:,} input ({usage['cacheRead']:,} cached), "
        f"{usage['output']:,} output. Cost: {cost}"
    )


if __name__ == "__main__":
    sys.exit(main())
