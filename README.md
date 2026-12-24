# ppi

A small coding agent for the terminal, written in Python: a port of pi's concepts, built to be extended through Python extensions and packages. It is at an early stage: it answers one prompt with an Anthropic model, which can read files and run shell commands.

```sh
uv sync
export ANTHROPIC_API_KEY=...
uv run ppi -p "Which tests does this project have?"
```

As in pi, nothing asks before a command runs: the model can do whatever your user account can. When a command ends, so does everything it left running in the background. Output that is too long for the model is saved in full to a `ppi-bash-*.log` file in the temporary directory, which only you can read.

Every conversation is saved as a session in `~/.ppi/sessions/`, in pi's own file format, so pi can open a copy of it. A session can contain secrets: it holds everything you and the model wrote, and what the tools returned. Only your user account can read the files. Use `--no-session` to save nothing.

It is published as `ppi-agent`, because an unrelated project owns the name `ppi` on PyPI. Contributors and coding agents should start with [AGENTS.md](AGENTS.md).
