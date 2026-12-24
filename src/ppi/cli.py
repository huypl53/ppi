import argparse
import asyncio
import io
import os
import signal
import sys
import threading
from functools import partial
from importlib.metadata import version
from typing import TextIO

from ppi import (
    AgentEvent,
    ExtensionError,
    PpiError,
    Usage,
    create_agent_session,
    load_settings,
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
    parser.add_argument(
        "--no-session", action="store_true", help="do not save the conversation"
    )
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
        help="load an extension from a Python file (can be repeated)",
    )
    parser.add_argument("prompt", nargs="?")
    args = parser.parse_args()
    if not args.print and args.prompt is None:
        parser.print_help()
        return 0
    if not (args.print and args.prompt):
        parser.error("-p and a prompt must be given together")
    # A character that stdout cannot show must not end the run and lose the answer.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")
    answer = _reserve_stdout()
    try:
        return asyncio.run(
            _print_answer(
                args.prompt,
                answer,
                model=args.model,
                persist=not args.no_session,
                show_usage=args.usage,
                extensions=args.extensions,
            )
        )
    except PpiError as error:
        print(error, file=sys.stderr)
    except BrokenPipeError:
        # The reader has gone. Python would fail again when it flushes stdout at exit.
        if answer:
            os.dup2(os.open(os.devnull, os.O_WRONLY), answer.fileno())
    return 1


def _reserve_stdout() -> TextIO | None:
    """The stdout, for the answer alone. As in pi, all else that is printed goes to stderr.

    So does the output of other programs that an extension runs, unlike in pi.
    """
    if not sys.stderr:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
        # Otherwise the next file that is opened would get what programs print there.
        os.dup2(sys.stderr.fileno(), 2)
        # It may already be 2, and then dup2 does not make programs inherit it.
        os.set_inheritable(2, True)
    answer = sys.stdout
    if isinstance(answer, io.TextIOWrapper):
        number = answer.fileno()
        answer = open(  # noqa: SIM115, open until the end
            os.dup(number), "w", encoding=answer.encoding, errors=answer.errors
        )
        os.dup2(sys.stderr.fileno(), number)
        sys.stdout = sys.stderr
    return answer


async def _print_answer(
    prompt: str,
    answer: TextIO | None,
    *,
    model: str | None,
    persist: bool,
    show_usage: bool,
    extensions: list[str],
) -> int:
    # Dying at once would leave the shell commands of the agent running, and the end of
    # the conversation unsaved.
    received: list[int] = []
    loop, task = asyncio.get_running_loop(), asyncio.current_task()
    assert task

    def stop(number: int, _: object) -> None:
        received.append(number)
        if len(received) == 2:
            # Usually too late to matter, because the second cancel ends the prompt. But
            # the event loop may be stuck, for example if nobody reads our output.
            timer = threading.Timer(0.5, os._exit, [128 + number])
            timer.daemon = True
            timer.start()
        loop.call_soon_threadsafe(task.cancel)

    # Under nohup a signal is ignored, and has to stay so.
    numbers = [
        number
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
        if signal.getsignal(number) != signal.SIG_IGN
    ]
    # Not loop.add_signal_handler(), which does nothing while the event loop is stuck.
    for number in numbers:
        signal.signal(number, stop)
    try:
        return await _run_prompt(
            prompt,
            answer,
            model=model,
            persist=persist,
            show_usage=show_usage,
            extensions=extensions,
        )
    except asyncio.CancelledError:
        if not received:
            raise
    finally:
        for number in numbers:
            signal.signal(number, signal.SIG_DFL)
    # Returning would first wait for the threads of tools that hang.
    if received[0] == signal.SIGINT:
        # As in pi. A shell script that runs us stops only if the signal ended us.
        os.kill(os.getpid(), signal.SIGINT)
    os._exit(128 + received[0])


async def _run_prompt(
    prompt: str,
    answer: TextIO | None,
    *,
    model: str | None,
    persist: bool,
    show_usage: bool,
    extensions: list[str],
) -> int:
    unloaded: list[ExtensionError] = []

    def report(error: ExtensionError) -> None:
        print(error, file=sys.stderr)
        if error.event is None:
            unloaded.append(error)

    async with await create_agent_session(
        model=model,
        settings=load_settings(),
        persist=persist,
        extensions=extensions,
        on_extension_error=report,
    ) as session:
        if unloaded:
            # As in pi. One of them may be the gate that the user relies on.
            return 1
        if session.model.cost is None:
            print(
                f"Warning: the prices of {session.model.provider}/{session.model.id} "
                "are not known, so its cost is recorded as zero. Set them in "
                "~/.ppi/settings.json.",
                file=sys.stderr,
            )
        session.subscribe(partial(_print_event, answer))
        await session.prompt(prompt)
        last = session.messages[-1]
        if show_usage:
            print(
                _describe(session.usage, session.model.cost is not None),
                file=sys.stderr,
            )
    if last["role"] == "assistant":
        if last["stopReason"] in ("error", "aborted"):
            print(last.get("errorMessage"), file=sys.stderr)
            return 1
        if last["stopReason"] == "length":
            print(
                "The answer was truncated: the model reached its output "
                "limit. Ask for a shorter one.",
                file=sys.stderr,
            )
            return 1
    return 0


def _print_event(answer: TextIO | None, event: AgentEvent) -> None:
    if event["type"] == "message_update":
        update = event["assistantMessageEvent"]
        if update["type"] == "text_delta":
            print(update["delta"], end="", file=answer, flush=True)
    elif event["type"] == "message_end":
        message = event["message"]
        if message["role"] == "assistant" and any(
            block["type"] == "text" for block in message["content"]
        ):
            print(file=answer, flush=True)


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
