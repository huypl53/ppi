# ppi

A small coding agent for the terminal, written in Python. You talk to a model that can read, edit and write files and run shell commands in your project, and you extend it with Python files and packages. The ideas and the format of the sessions come from the coding agent pi.

## Start

You need macOS or Linux, [uv](https://docs.astral.sh/uv/getting-started/installation/) and an API key of Anthropic. For another service or a model on your own computer, see [how to choose a model](first-use.md#choose-a-model).

```sh
uv tool install ppi-agent
export ANTHROPIC_API_KEY=your-key
ppi -p "Which files are in this directory?"
```

Do not install `ppi` from PyPI: that is another project. This one is called `ppi-agent`.

To get what is not released yet, install from GitHub with `uv tool install --reinstall git+https://github.com/huypl53/ppi`, which needs git. Run it again to update. Add `@BRANCH`, `@TAG` or `@COMMIT` to the address for another version than `master`.

!!! warning "Permissions and secrets"
    **Nothing asks before a command runs or a file changes**: the model can do whatever your user account can. [Sessions can contain secrets](first-use.md#go-on-later), and [packages run with full access to your system](packages.md).

## Guides

1. [First use](first-use.md) — conversations, models, sessions, and what `ppi` reads from your project.
2. [Write an extension](extensions.md) — give the model a tool, block a command, add a command of your own.
3. [Packages](packages.md) — install extensions of others, and share yours.
4. [Use ppi in your program](sdk.md) — the Python SDK.

## Reference

- [How ppi runs](reference/running.md) — models, thinking levels, sessions, compaction, and flags.
- [Instructions, skills and prompt templates](reference/guidance.md) — project and user guidance files.
- [Project Trust](reference/project-trust.md) — approval before loading project-local code and settings.
- [Built-in extensions](reference/built-in-extensions.md) — `todo`, `subagent`, `background`, `trace`, `loop_guard`, `presets`, `fallback` and `check`.
- [Extensions in detail](reference/extensions.md) — discovery order, events, images, and lifecycle.
- [Child sessions](reference/child-sessions.md) — spawning isolated agent conversations from extensions or the SDK.
- [Packages in detail](reference/packages.md) — shared environment, conflict handling, and entry points.
- [Audit](reference/audit.md) — recording what extensions changed and what you approved.

## Architecture

- [Glossary](glossary.md) — domain terms used across `ppi`.
- [ADR 0001](adr/0001-port-pi-concepts-not-its-runtime.md) — port pi's concepts, not its TypeScript runtime.
- [ADR 0002](adr/0002-share-pis-session-format.md) — share pi's session format.
- [ADR 0003](adr/0003-one-shared-environment-for-packages.md) — one shared environment for all packages.
- [ADR 0004](adr/0004-project-trust-is-bound-to-the-directory.md) — Project Trust is bound to the directory.
- [ADR 0005](adr/0005-a-child-session-loads-what-its-parent-loaded.md) — a child session loads what its parent loaded.

Contributors and coding agents start with [AGENTS.md](https://github.com/huypl53/ppi/blob/master/AGENTS.md).
