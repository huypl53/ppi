# Use ppi in your program

The command `ppi` is built on a Python library, which your program can use as well. Add it with `uv add ppi-agent`, and import `ppi`. The program needs the API key in the environment, as the command does.

## Ask, and show the answer

```python
import asyncio

from ppi import AgentEvent, create_agent_session


def show(event: AgentEvent) -> None:
    if event["type"] == "message_update":
        update = event["assistantMessageEvent"]
        if update["type"] == "text_delta":
            print(update["delta"], end="", flush=True)
    elif event["type"] == "message_end" and event["message"]["role"] == "assistant":
        # A failure of the provider is not raised.
        print(event["message"].get("errorMessage", ""))


async def main() -> None:
    async with await create_agent_session() as session:
        session.subscribe(show)
        await session.prompt("Which files are in this directory?")
        await session.prompt("Which one is the largest?")


asyncio.run(main())
```

- The agent works in the current directory with the same four tools as the command, and nothing asks before it uses them. `tools=["read"]` allows only some, and `tools=[]` none.
- `session.set_model()` and `session.set_thinking_level()` choose the model and the level of thinking from the next request on, as a command of an extension can. A continued session has the level again.
- `session.thinking_levels` lists the thinking levels that the present model takes, which are the ones to offer a user. A model that cannot be asked to think only takes `off`.
- `session.known_models` lists the models that are built in, in the settings or from an extension, each a `Model` with its limits and prices. What is not known is `None`, and `key_variable` names the environment variable that has to hold the key.
- `settings=` takes what `~/.ppi/settings.json` takes, such as `{"httpIdleTimeoutMs": 900000}` for a model that thinks for minutes without sending anything, and raises a `SettingsError` that names the key for a wrong value. The settings of a project are read with `discover=True`, once it is trusted.
- `prompt` returns once the agent is done. While it works, `steer` and `follow_up` queue a message, `abort` stops it and sub-agents in the background, and a second `prompt` raises a `SessionBusyError`.
- `prompt(text, images=[...])` sends images after the text, each as `{"type": "image", "data": base64.b64encode(data).decode(), "mimeType": "image/png"}`. The session keeps them. A model that does not read images gets a note in their place. A wrong block raises a `TypeError` or `ValueError` before anything is sent or saved, and so do images with a text that runs a command of an extension. `steer`, `follow_up` and `send_user_message` take only text: to queue images, pass `streaming_behavior` to `prompt`. See [Images](reference/extensions.md#images).
- `session.context_usage` tells how full the context is now, with `tokens`, `contextWindow` and `percent`. What is not known is None, such as the tokens before the first request, or the share if the model's window is not known. It is the number that decides when the conversation is compacted. `session.usage` counts the tokens and the cost of the whole session, also those of sub-agents.
- The session is saved like those of the command, and [can contain secrets](first-use.md#go-on-later). `persist=False` saves nothing. `session_file=next(list_sessions()).path` continues the latest one of the current directory: `list_sessions()` is an iterator of `SessionInfo`, latest first. `fork_session` and `import_session` make new ones.
- `session.get_branch()` returns copies of the entries of the session on the present branch, oldest first, as they are in its file, or would be with `persist=False`. So you can keep a log of your own. It also has [what an extension changed](reference/audit.md#what-an-extension-changed), if `auditChanges` is on.
- `await create_agent_session(replaces=session)` leaves a session for a new one, as `/new` does, and together with `session_file` for that one, as `/resume` does. It closes the old one only once the new one has loaded. If it raises, you can go on in the old one unless its `is_closed` is true.
- All errors that `ppi` raises on purpose are a `PpiError`.

The docstrings of `create_agent_session` and `AgentSession` have the rest.

## Give the model your own functions

An [extension](extensions.md) can be a function of your program:

```python
import asyncio

from ppi import ExtensionAPI, create_agent_session

PRICES = {"tea": 3, "coffee": 4}


def shop(pi: ExtensionAPI) -> None:
    @pi.register_tool
    def price(item: str) -> str:
        """Look up what an item costs."""
        return f"{PRICES[item]} euros"


async def main() -> None:
    async with await create_agent_session(
        extensions=[shop], tools=["price"], persist=False
    ) as session:
        await session.prompt("What does tea cost?")
        print(session.last_assistant_text)


asyncio.run(main())
```

An extension that does not load is left out, and the error is logged. **If you rely on a permission gate, pass `on_extension_error`**, a function that gets the error and raises it. Then there is no session without the gate.

An extension can start the agent in `session_start`. Wait for that with `await session.wait_for_idle()`.

## Answer the questions of extensions

Without a `UserInterface`, nobody answers a dialog. Yours can ask a user, or decide itself, as here for the `push.py` of [the guide on extensions](extensions.md#commands-options-and-questions):

```python
import asyncio

from ppi import UserInterface, create_agent_session


class Desk(UserInterface):
    def notify(self, message: str, type: str = "info") -> None:
        print(message)

    async def confirm(self, title: str, message: str = "") -> bool | None:
        return message == "git push origin dev"


async def main() -> None:
    async with await create_agent_session(
        extensions=["push.py"], ui=Desk(), flags={"remote": "origin"}
    ) as session:
        for command in session.commands:
            print(f"/{command.name}: {command.description}")
        await session.prompt("/push dev")


asyncio.run(main())
```

What your class does not override does nothing, and gives no answer. Set `has_user = False` in it if nobody can answer: then no dialog reaches it, and `notify` gets [what `ppi -p` shows](reference/extensions.md#commands-flags-and-dialogs). The task that shows a dialog is cancelled when the run or the session ends. `prompt` runs commands, so do not pass it a text that starts with a slash and that you do not trust.

## Load what the user has

A session loads only what you give it: no settings, no instructions, and nothing from the project. With `discover=True` it finds what the command finds. For the files of a project, somebody has to decide whether to [trust](reference/project-trust.md) it:

```python
import asyncio

from ppi import (
    ProjectInfo,
    create_agent_session,
    load_project_trust,
    save_project_trust,
)


async def choose(project: ProjectInfo) -> bool | None:
    decision = load_project_trust(project.path)
    if decision is None:
        for resource in project.resources:
            print(f"{resource.kind}: {resource.path}")
        answer = await asyncio.to_thread(input, "Load these files? (yes or no) ")
        if answer in ("yes", "no"):
            decision = answer == "yes"
            save_project_trust(project.path, decision)
    return decision


async def main() -> None:
    async with await create_agent_session(
        discover=True, trust_project=choose
    ) as session:
        for warning in session.warnings:
            print(warning)
        print(session.extensions)


asyncio.run(main())
```

`warnings` names the files that were left out. `await session.reload()` loads everything again, and asks `choose` again.

[Packages](packages.md) are ordinary dependencies of your program, in its own environment. It never sees those of the `ppi` command. Name the ones that you want, as in `packages=["ppi-dependency-check"]`, or pass `packages=find_packages()` for all that are installed there, also those that only another library needs. Their skills and prompt templates come along, also without `discover`. A name that is not installed raises a `PpiError`.
