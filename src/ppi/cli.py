import argparse
import asyncio
import io
import os
import signal
import sys
from importlib.metadata import version

from ppi import AgentEvent, ExtensionError, PpiError, create_agent_session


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
    try:
        return asyncio.run(
            _print_answer(
                args.prompt, persist=not args.no_session, extensions=args.extensions
            )
        )
    except PpiError as error:
        print(error, file=sys.stderr)
    except BrokenPipeError:
        # The reader has gone. Python would fail again when it flushes stdout at exit.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return 1


async def _print_answer(prompt: str, *, persist: bool, extensions: list[str]) -> int:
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
        return await _run_prompt(prompt, persist=persist, extensions=extensions)
    except asyncio.CancelledError:
        if received:
            return 128 + received[0]
        raise


async def _run_prompt(prompt: str, *, persist: bool, extensions: list[str]) -> int:
    async with await create_agent_session(
        persist=persist,
        extensions=extensions,
        on_extension_error=_print_extension_error,
    ) as session:
        session.subscribe(_print_event)
        await session.prompt(prompt)
        answer = session.messages[-1]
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


def _print_extension_error(error: ExtensionError) -> None:
    print(error, file=sys.stderr)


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
