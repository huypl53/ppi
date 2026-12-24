import argparse
import asyncio
import io
import os
import signal
import sys
from importlib.metadata import version
from pathlib import Path

from ppi import (
    AgentEvent,
    PpiError,
    SessionInfo,
    Usage,
    create_agent_session,
    fork_session,
    import_session,
    list_sessions,
    load_settings,
    session_info,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="A small coding agent for the terminal."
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
        help="continue this session, where the start of an ID is enough",
    )
    sessions.add_argument(
        "--fork",
        metavar="PATH|ID",
        help="choose a message of this session, and go on in a new one from before it",
    )
    sessions.add_argument(
        "--import",
        dest="source",
        metavar="PATH",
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
    parser.add_argument("prompt", nargs="?")
    args = parser.parse_args()
    if len(sys.argv) == 1:
        parser.print_help()
        return 0
    if not (args.print and args.prompt):
        parser.error("-p and a prompt must be given together")
    # A character that stdout cannot show must not end the run and lose the answer.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")
    try:
        return asyncio.run(
            _print_answer(
                args.prompt,
                session_file=_session_file(args),
                name=args.name,
                model=args.model,
                persist=not args.no_session,
                show_usage=args.usage,
            )
        )
    except PpiError as error:
        print(error, file=sys.stderr)
    except BrokenPipeError:
        # The reader has gone. Python would fail again when it flushes stdout at exit.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return 1


def _session_file(args: argparse.Namespace) -> Path | None:
    """The session to continue, or None for a new one."""
    if args.source:
        return import_session(args.source)
    if args.session:
        return _find_session(args.session)
    if args.fork:
        info = session_info(_find_session(args.fork))
        messages = list(info.user_messages.items())
        if not messages:
            raise PpiError(f"{info.path} has no message to fork from.")
        index = _choose("message", [_one_line(text) for _, text in messages])
        return fork_session(info.path, messages[index][0])
    if args.resume:
        found = list(list_sessions())
        if not found:
            raise PpiError("This directory has no session yet.")
        # The latest one last, where the user is looking.
        found.reverse()
        return found[_choose("session", [_title(info) for info in found])].path
    if args.latest and (latest := next(list_sessions(), None)):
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


def _title(info: SessionInfo) -> str:
    title = info.name or next(iter(info.user_messages.values()), "(no messages)")
    time = info.modified.astimezone().strftime("%Y-%m-%d %H:%M")
    return f"{time}  {_one_line(info.id)[:8]}  {_one_line(title)}"


def _one_line(text: str) -> str:
    """A start of the text that cannot control the terminal, also if it was imported."""
    line = " ".join(text[:500].split())[:80]
    return "".join(char if char.isprintable() else "?" for char in line)


def _choose(what: str, options: list[str]) -> int:
    # On stderr, because stdout is for the answer.
    for number, option in enumerate(options, 1):
        print(f"{number:4}  {option}", file=sys.stderr)
    print(f"Number of the {what}: ", end="", file=sys.stderr, flush=True)
    try:
        answer = sys.stdin.readline().strip()
    except KeyboardInterrupt:
        answer = ""
    if answer.isdecimal() and 1 <= int(answer) <= len(options):
        return int(answer) - 1
    raise PpiError(f"No {what} was chosen. Enter a number from 1 to {len(options)}.")


async def _print_answer(
    prompt: str,
    *,
    session_file: Path | None,
    name: str | None,
    model: str | None,
    persist: bool,
    show_usage: bool,
) -> int:
    # Dying at once would leave the shell commands of the agent running.
    received: list[int] = []
    loop, task = asyncio.get_running_loop(), asyncio.current_task()

    def stop(number: int) -> None:
        received.append(number)
        if task:
            task.cancel()

    for number in (signal.SIGTERM, signal.SIGHUP):
        # Under nohup the signal is ignored, and has to stay so.
        if signal.getsignal(number) != signal.SIG_IGN:
            loop.add_signal_handler(number, stop, number)
    try:
        return await _run_prompt(
            prompt,
            session_file=session_file,
            name=name,
            model=model,
            persist=persist,
            show_usage=show_usage,
        )
    except asyncio.CancelledError:
        if received:
            return 128 + received[0]
        raise


async def _run_prompt(
    prompt: str,
    *,
    session_file: Path | None,
    name: str | None,
    model: str | None,
    persist: bool,
    show_usage: bool,
) -> int:
    async with await create_agent_session(
        model=model,
        settings=load_settings(),
        persist=persist,
        session_file=session_file,
    ) as session:
        if name is not None:
            session.set_name(name)
        if session.model.cost is None:
            print(
                f"Warning: the prices of {session.model.provider}/{session.model.id} "
                "are not known, so its cost is recorded as zero. Set them in "
                "~/.ppi/settings.json.",
                file=sys.stderr,
            )
        session.subscribe(_print_event)
        await session.prompt(prompt)
        answer = session.messages[-1]
        if show_usage:
            print(
                _describe(session.usage, session.model.cost is not None),
                file=sys.stderr,
            )
    if answer["role"] == "assistant":
        if answer["stopReason"] == "error":
            print(answer.get("errorMessage"), file=sys.stderr)
            return 1
        if answer["stopReason"] == "length":
            print(
                "The answer was truncated: the model reached its output "
                "limit. Ask for a shorter one.",
                file=sys.stderr,
            )
            return 1
    return 0


def _print_event(event: AgentEvent) -> None:
    if event["type"] == "message_update":
        update = event["assistantMessageEvent"]
        if update["type"] == "text_delta":
            print(update["delta"], end="", flush=True)
    elif event["type"] == "message_end":
        message = event["message"]
        if message["role"] == "assistant" and any(
            block["type"] == "text" for block in message["content"]
        ):
            print(flush=True)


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
