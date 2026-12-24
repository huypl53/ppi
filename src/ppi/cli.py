import argparse
import asyncio
import io
import os
import signal
import sys
import threading
from importlib.metadata import version

from ppi import AgentEvent, PpiError, create_agent_session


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
        return asyncio.run(_print_answer(args.prompt, persist=not args.no_session))
    except PpiError as error:
        print(error, file=sys.stderr)
    except BrokenPipeError:
        # The reader has gone. Python would fail again when it flushes stdout at exit.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return 1


async def _print_answer(prompt: str, *, persist: bool) -> int:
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
        return await _run_prompt(prompt, persist=persist)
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


async def _run_prompt(prompt: str, *, persist: bool) -> int:
    async with await create_agent_session(persist=persist) as session:
        session.subscribe(_print_event)
        await session.prompt(prompt)
        answer = session.messages[-1]
    if answer["role"] == "assistant":
        if answer["stopReason"] in ("error", "aborted"):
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
