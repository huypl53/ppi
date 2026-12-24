# ppi

A small coding agent for the terminal, written in Python: a port of pi's concepts, built to be extended through Python extensions and packages. It is at an early stage: it answers one prompt with an Anthropic model, without tools.

```sh
uv sync
export ANTHROPIC_API_KEY=...
uv run ppi -p "Why is the sky blue?"
```

Every conversation is saved as a session in `~/.ppi/sessions/`, in pi's own file format, so pi can open a copy of it. A session can contain secrets: it holds everything you and the model wrote. Only your user account can read the files. Use `--no-session` to save nothing.

It is published as `ppi-agent`, because an unrelated project owns the name `ppi` on PyPI. Contributors and coding agents should start with [AGENTS.md](AGENTS.md).
