# ppi

A small coding agent for the terminal, written in Python: a port of pi's concepts, built to be extended through Python extensions and packages. It is at an early stage: you talk to a model that can read, edit and write files and run shell commands, and it loads extensions.

```sh
uv sync
export ANTHROPIC_API_KEY=...
uv run ppi
uv run ppi -p "Which tests does this project have?"
```

`ppi` alone opens a conversation in the terminal, and `ppi -p` answers one prompt and exits. In a conversation, `/help` lists the commands and keys. While the agent works, Enter sends a message that steers it, and Alt-Enter one that waits until it is done. Ctrl-C stops the agent and gives you back what it has not been sent yet. Of tool output you see the last five lines: the session holds all that the model got.

The default model is Claude Opus 5.6. Choose another one with `--model provider/model`, or in `~/.ppi/settings.json`, where you can also add any endpoint that speaks OpenAI's chat completions API:

```json
{
  "defaultProvider": "ollama",
  "defaultModel": "qwen3-coder",
  "providers": {
    "ollama": {
      "baseUrl": "http://localhost:11434/v1",
      "models": [
        {
          "id": "qwen3-coder",
          "contextWindow": 32768,
          "maxTokens": 8192,
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }
        }
      ]
    },
    "my-service": { "baseUrl": "https://llm.example.com/v1", "apiKey": "$MY_SERVICE_KEY" }
  }
}
```

- `anthropic` and `openai` are built in. They read their keys from `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`.
- `openai` uses OpenAI's Responses API, and every other provider chat completions. `"api": "openai-responses"` or `"api": "openai-completions"` in a provider chooses the other one. OpenAI is asked to store nothing.
- `apiKey` names the environment variable that holds the key. Keys are never stored in the file. Leave it out if the endpoint needs none.
- An entry in `models` adds a model, or changes the given fields of a built-in one. `cost` is in USD per million tokens. If the prices of a model are not known, `ppi` warns and records a cost of zero.

`--usage` shows the tokens and cost after the answer. Project settings are not read yet.

As in pi, nothing asks before a command runs or a file changes: the model can do whatever your user account can. A process that a command leaves in the background, such as a server, keeps running when the command ends, and also when `ppi` does: stop it yourself, or ask the model to. A command that times out or is interrupted is killed with everything it started. Output that is too long for the model is saved in full to a `ppi-bash-*.log` file in the temporary directory, which only you can read.

Every conversation is saved as a session in `~/.ppi/sessions/`, in pi's own file format, so pi can open a copy of it. A session can contain secrets: it holds everything you and the model wrote, and what the tools returned. Only your user account can read the files. Use `--no-session` to save nothing.

- `ppi -c` continues the latest session of the current directory. `-r` lets you choose one, and `--session` takes a path or the start of an ID. `-n` gives a session a name.
- `--fork` takes a path or an ID, lets you choose one of your messages, and goes on from before it in a new session. You can also choose the whole session. The old one stays as it is.
- `--import` copies a session of pi, and continues the copy. `ppi` never writes to pi's own files.

A session works in the directory it was started in, also when you continue it from another one. A fork moves to the current directory. Only one process can have a session open.

Ctrl-C stops the agent, and in a conversation you can go on typing. Tools get two seconds to clean up, and the session then holds the answer so far and a result for every call, so that it can be continued. A second Ctrl-C does not wait for them. Only a change to a file that has begun gets up to five seconds more. If it hangs even then, the session says that it may still take effect. As in pi, a process that a command started in a session of its own, for example with `setsid`, is not stopped.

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

An extension runs with all the rights of your user account. `ppi` stops before it asks the model if one does not load. Through the SDK, such an extension is reported and left out unless you raise the error in `on_extension_error`, so do that if you rely on a permission gate.

An extension that fails later is reported, and the agent goes on. A `tool_call` handler that fails blocks the call. A tool reports a failure by raising an exception, whose text the model then gets. A `tool_result` handler that fails or is interrupted lets the original result through, so do not count on one to keep secrets from the model.

A gate sees the default values of a typed tool, but not those that JSON cannot hold, a `default_factory`, the defaults inside of a nested model, or what a tool with a raw JSON Schema does about missing arguments.

On Ctrl-C, `ctx.signal` is set first. Two seconds later, the tools and handlers that still run are cancelled. Only a change that the built-in `edit` or `write` has begun is finished first. No other tool starts after the signal. Do not await `abort()` or `close()` of the session in a tool or a handler, because they wait for it to end.

Only ppi creates `ExtensionContext` and `ToolContext`, and later versions may add fields to them. Keep the state of an extension inside of `extension()`, because each session calls it again. Handlers and tools run in tasks of their own, so a context variable that a gate sets does not reach the tool. What an extension or a program that it starts prints goes to stderr, so that stdout holds only the answer. In a conversation it is shown above the prompt, and reading from stdin gives them nothing.
