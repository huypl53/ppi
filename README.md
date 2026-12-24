# ppi

A small coding agent for the terminal, written in Python: a port of pi's concepts, built to be extended through Python extensions and packages. It is at an early stage: it answers one prompt with a model that can read, edit and write files and run shell commands, and it loads extensions, also from packages.

```sh
uv sync
export ANTHROPIC_API_KEY=...
uv run ppi -p "Which tests does this project have?"
```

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

`--usage` shows the tokens and cost after the answer. Project settings are not read yet. `packages` lists the installed [packages](#packages).

As in pi, nothing asks before a command runs or a file changes: the model can do whatever your user account can. A process that a command leaves in the background, such as a server, keeps running when the command ends, and also when `ppi` does: stop it yourself, or ask the model to. A command that times out or is interrupted is killed with everything it started. Output that is too long for the model is saved in full to a `ppi-bash-*.log` file in the temporary directory, which only you can read.

Every conversation is saved as a session in `~/.ppi/sessions/`, in pi's own file format, so pi can open a copy of it. A session can contain secrets: it holds everything you and the model wrote, and what the tools returned. Only your user account can read the files. Use `--no-session` to save nothing.

- `ppi -c -p "..."` continues the latest session of the current directory. `-r` lets you choose one, and `--session` takes a path or the start of an ID. `-n` gives a session a name.
- `--fork` takes a path or an ID, lets you choose one of your messages, and goes on from before it in a new session. You can also choose the whole session. The old one stays as it is.
- `--import` copies a session of pi, and continues the copy. `ppi` never writes to pi's own files.

A session works in the directory it was started in, also when you continue it from another one. A fork moves to the current directory. Only one process can have a session open.

If the provider is overloaded, limits the rate or drops the connection, the request is sent again after 2, 4 and 8 seconds, as in pi. What went wrong is shown on stderr. Text of an answer that broke off stays on stdout, and stderr says that it is incomplete. The session keeps every attempt, but the model does not see the failed ones. A wrong key, a refused request, an empty account and a full context are not tried again. A `retry-after` header is not read.

Ctrl-C stops the agent, also while it waits to try again. Tools get two seconds to clean up, and the session then holds the answer so far and a result for every call, so that it can be continued. A second Ctrl-C does not wait for them. Only a change to a file that has begun gets up to five seconds more. If it hangs even then, the session says that it may still take effect. As in pi, a process that a command started in a session of its own, for example with `setsid`, is not stopped.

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

Only ppi creates `ExtensionContext` and `ToolContext`, and later versions may add fields to them. Keep the state of an extension inside of `extension()`, because each session calls it again. Handlers and tools run in tasks of their own, so a context variable that a gate sets does not reach the tool. What an extension prints goes to stderr, so that stdout holds only the answer.

## Packages

A package is a standard Python distribution that names its extensions as entry points. It can have several, and dependencies of its own:

```toml
[project]
name = "my-package"
version = "0.1.0"
dependencies = ["humanize"]

[project.entry-points."ppi.extensions"]
word-count = "my_package:extension"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

```sh
ppi install ./my-package
```

**A package runs with all the rights of your user account**: when it is built, when `ppi install` checks that its extensions can be imported, and whenever `ppi` starts. Read its code before you install it. Its dependencies, and what it needs to be built, are downloaded from PyPI, or from the index that you have configured for uv.

- Edits to the code apply when `ppi` starts next. Install the package again after you change its entry points or dependencies.
- Its extensions load after those given with `-e`. If one does not load, `ppi` stops, as it does for `-e`.
- `ppi` keeps its packages in an environment of its own in `~/.ppi/packages/`. It does not touch the virtual environment of your project. All packages share it, so two that need different versions of a library cannot be installed together.
- An install that fails or is interrupted changes nothing.
- `packages` in `~/.ppi/settings.json` lists the directories. A relative path starts at `~/.ppi`. To remove a package, remove it from the list. When the list or `ppi` itself has changed, the next start prepares the environment again, which can need the network.
- So far, only a directory can be installed.

An application that uses the SDK does not see these packages. It can pass entry points of its own environment: `create_agent_session(extensions=[*entry_points(group="ppi.extensions")])`, with `entry_points` from `importlib.metadata`.
