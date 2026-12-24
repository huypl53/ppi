# Write an extension

An extension is a Python file with a function named `extension`. **It runs with all the rights of your user account**, so read one before you use it.

## The first one

This one gives the model a tool, and blocks a command. Save it as `my_extension.py`:

```python
from ppi import (
    ExtensionAPI,
    ExtensionContext,
    ToolCallDecision,
    ToolCallEvent,
    ToolContext,
)


def extension(pi: ExtensionAPI) -> None:
    @pi.register_tool
    def count_words(path: str, ctx: ToolContext) -> str:
        """Count the words in a text file."""
        ctx.progress(f"Reading {path}")
        with open(f"{ctx.cwd}/{path}", encoding="utf-8") as file:
            return str(len(file.read().split()))

    @pi.on("tool_call")
    def gate(event: ToolCallEvent, ctx: ExtensionContext) -> ToolCallDecision | None:
        if event["toolName"] == "bash" and "rm -rf" in event["input"]["command"]:
            return {"block": True, "reason": "rm -rf is not allowed here."}
        return None
```

```sh
ppi -e my_extension.py -p "How many words does README.md have?"
```

- The model is told the name of the function, its docstring and its type hints. Arguments that do not fit the types never reach your code.
- To report a failure, raise an exception. The model gets its text.
- There are 21 events, such as `session_start`, `input`, `tool_call`, `tool_result` and `agent_end`. The docstrings of `register_tool` and `on` tell what each one is for and may change. This shows them, in the directory where you [cloned `ppi`](../README.md#start):

```sh
uvx --from ./ppi python -m pydoc ppi.ExtensionAPI
```

## Keep it

Put the file into `~/.ppi/extensions/`, and `ppi` loads it in every conversation. Extensions in `.ppi/extensions/` of a project load once you [trust](reference/project-trust.md) the project. After an edit, `/reload` loads all of them again, and the conversation goes on. To share an extension, or to use other libraries, make a [package](packages.md).

## Commands, options and questions

An extension can add slash commands and command-line options, and ask the user. Save this one as `push.py`:

```python
from ppi import ExtensionAPI, ExtensionContext, ToolCallDecision, ToolCallEvent


def extension(pi: ExtensionAPI) -> None:
    pi.register_flag("allow-push", description="Let the agent push without asking")
    pi.register_flag("remote", type=str, default="origin", description="Where to push")

    @pi.register_command("push")
    async def push(args: str, ctx: ExtensionContext) -> None:
        """Push a branch, or else the current one."""
        command = ["push", str(pi.get_flag("remote")), args or "HEAD"]
        result = await pi.exec("git", command, signal=ctx.signal)
        if result.code != 0:
            raise RuntimeError(result.stderr)
        ctx.ui.notify(result.stderr)

    @pi.on("tool_call")
    async def gate(
        event: ToolCallEvent, ctx: ExtensionContext
    ) -> ToolCallDecision | None:
        if event["toolName"] != "bash" or pi.get_flag("allow-push"):
            return None
        command = event["input"]["command"]
        if "git push" not in command:
            return None
        if await ctx.ui.confirm("Let the agent push?", command) is not True:
            return {"block": True, "reason": "The user has not approved this."}
        return None
```

```sh
ppi -e push.py --remote backup
```

Now `/push` pushes to `backup`, and the agent has to ask you before it does. The question is a **dialog**, and `ctx.ui` also has `select`, `input`, `notify` and `set_status`. For their arguments, run the `pydoc` command from above with `ppi.UserInterface`.

**No answer is `None`, and is not a "no".** You get it at once if there is no user, as with `ppi -p`, and also when the user closes the dialog with Ctrl-C or Escape, or the run ends. A permission gate must therefore allow a call only if `confirm` `is True`, or if `select` returned the very option that allows it.

## Before you go on

- Keep the state of an extension inside of `extension()`, because each session and each reload calls it again.
- Make a tool `async` if it uses the actions of `pi`, such as `exec`, or opens a dialog.
- A handler that is not `async` stops everything else while it runs, so it must be quick.
- An extension that is loaded after a gate can still change the input that the gate has allowed. So keep a gate in `~/.ppi/extensions/` under a name that comes last, and not in `-e`, which loads first. [More about that](reference/extensions.md#requests-and-changes).
- A gate that looks for a text such as `rm -rf` prevents accidents. It does not stop a model that writes the command in another way.

[The reference](reference/extensions.md) has the rest: the [inputs of the built-in tools](reference/extensions.md#inputs-of-the-built-in-tools), messages of your own, data in the session, other models and providers, reloads and what happens on Ctrl-C. An extension can also start [child sessions](reference/child-sessions.md).
