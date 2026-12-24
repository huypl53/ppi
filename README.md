# ppi

A small coding agent for the terminal, written in Python: a port of pi's concepts, built to be extended through Python extensions and packages. It is at an early stage: it answers one prompt with an Anthropic model, which can read files and run shell commands, and it loads extensions.

```sh
uv sync
export ANTHROPIC_API_KEY=...
uv run ppi -p "Which tests does this project have?"
```

As in pi, nothing asks before a command runs: the model can do whatever your user account can. A process that a command leaves in the background, such as a server, keeps running when the command ends, and also when `ppi` does: stop it yourself, or ask the model to. A command that times out or is interrupted is killed with everything it started. Output that is too long for the model is saved in full to a `ppi-bash-*.log` file in the temporary directory, which only you can read.

Every conversation is saved as a session in `~/.ppi/sessions/`, in pi's own file format, so pi can open a copy of it. A session can contain secrets: it holds everything you and the model wrote, and what the tools returned. Only your user account can read the files. Use `--no-session` to save nothing.

It is published as `ppi-agent`, because an unrelated project owns the name `ppi` on PyPI. Contributors and coding agents should start with [AGENTS.md](AGENTS.md).

## Extensions

An extension is one Python file with a function named `extension`. This one adds a tool, and blocks a command:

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
uv run ppi -e my_extension.py -p "How many words does README.md have?"
```

`register_tool` and `on` document the rest: a raw JSON Schema instead of type hints, prompt guidance, sequential tools, and the other events. An application passes the same function to `create_agent_session(extensions=[extension])`.

An extension runs with all the rights of your user account. One that fails to load is reported on stderr and left out, and `ppi` goes on without it, so look there before you rely on a permission gate. A gate that fails later blocks the call.
