# ppi

A small coding agent for the terminal, written in Python: a port of pi's concepts, built to be extended through Python extensions and packages. It is at an early stage: it answers one prompt, without tools.

```sh
uv sync
export ANTHROPIC_API_KEY=...
uv run ppi -p "Why is the sky blue?"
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
- `apiKey` names the environment variable that holds the key. Keys are never stored in the file. Leave it out if the endpoint needs none.
- An entry in `models` adds a model, or changes the given fields of a built-in one. `cost` is in USD per million tokens. If the prices of a model are not known, `ppi` warns and records a cost of zero.

`--usage` shows the tokens and cost after the answer. Project settings are not read yet.

Every conversation is saved as a session in `~/.ppi/sessions/`, in pi's own file format, so pi can open a copy of it. A session can contain secrets: it holds everything you and the model wrote. Only your user account can read the files. Use `--no-session` to save nothing.

It is published as `ppi-agent`, because an unrelated project owns the name `ppi` on PyPI. Contributors and coding agents should start with [AGENTS.md](AGENTS.md).
