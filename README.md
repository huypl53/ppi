# ppi

A small coding agent for the terminal, written in Python: a port of pi's concepts, built to be extended through Python extensions and packages. It is at an early stage: it answers one prompt with a model that can read, edit and write files and run shell commands.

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

`--usage` shows the tokens and cost after the answer. Project settings are not read yet.

As in pi, nothing asks before a command runs or a file changes: the model can do whatever your user account can. A process that a command leaves in the background, such as a server, keeps running when the command ends, and also when `ppi` does: stop it yourself, or ask the model to. A command that times out or is interrupted is killed with everything it started. Output that is too long for the model is saved in full to a `ppi-bash-*.log` file in the temporary directory, which only you can read.

Every conversation is saved as a session in `~/.ppi/sessions/`, in pi's own file format, so pi can open a copy of it. A session can contain secrets: it holds everything you and the model wrote, and what the tools returned. Only your user account can read the files. Use `--no-session` to save nothing.

- `ppi -c -p "..."` continues the latest session of the current directory. `-r` lets you choose one, and `--session` takes a path or the start of an ID. `-n` gives a session a name.
- `--fork` takes a path or an ID, lets you choose one of your messages, and goes on from before it in a new session. You can also choose the whole session. The old one stays as it is.
- `--import` copies a session of pi, and continues the copy. `ppi` never writes to pi's own files.

A session works in the directory it was started in, also when you continue it from another one. A fork moves to the current directory. Only one process can have a session open.

It is published as `ppi-agent`, because an unrelated project owns the name `ppi` on PyPI. Contributors and coding agents should start with [AGENTS.md](AGENTS.md).
