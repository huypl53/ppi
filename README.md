# ppi

A small coding agent for the terminal, written in Python. You talk to a model that can read, edit and write files and run shell commands in your project, and you extend it with Python files and packages. The ideas and the format of the sessions come from the coding agent pi.

## Start

You need macOS or Linux, [uv](https://docs.astral.sh/uv/getting-started/installation/) and an API key of Anthropic. For another service or a model on your own computer, see [how to choose a model](https://github.com/huypl53/ppi/blob/master/docs/first-use.md#choose-a-model).

```sh
uv tool install ppi-agent
export ANTHROPIC_API_KEY=your-key
ppi -p "Which files are in this directory?"
```

Do not install `ppi` from PyPI: that is another project. This one is called `ppi-agent`.

To get what is not released yet, install from GitHub with `uv tool install --reinstall git+https://github.com/huypl53/ppi`, which needs git. Run it again to update. Add `@BRANCH`, `@TAG` or `@COMMIT` to the address for another version than `master`.

**Nothing asks before a command runs or a file changes**: the model can do whatever your user account can. [Sessions can contain secrets](https://github.com/huypl53/ppi/blob/master/docs/first-use.md#go-on-later), and [packages run with full access to your system](https://github.com/huypl53/ppi/blob/master/docs/packages.md).

## Guides

The documentation is also published as a searchable site at [huypl53.github.io/ppi](https://huypl53.github.io/ppi/).

1. [First use](https://github.com/huypl53/ppi/blob/master/docs/first-use.md): conversations, models, sessions, and what `ppi` reads from your project.
2. [Write an extension](https://github.com/huypl53/ppi/blob/master/docs/extensions.md): give the model a tool, block a command, add a command of your own.
3. [Packages](https://github.com/huypl53/ppi/blob/master/docs/packages.md): install extensions of others, and share yours.
4. [Use ppi in your program](https://github.com/huypl53/ppi/blob/master/docs/sdk.md): the Python SDK.

All the details are in the reference: [how ppi runs](https://github.com/huypl53/ppi/blob/master/docs/reference/running.md), [instructions, skills and prompt templates](https://github.com/huypl53/ppi/blob/master/docs/reference/guidance.md), [Project Trust](https://github.com/huypl53/ppi/blob/master/docs/reference/project-trust.md), [built-in extensions](https://github.com/huypl53/ppi/blob/master/docs/reference/built-in-extensions.md), [extensions](https://github.com/huypl53/ppi/blob/master/docs/reference/extensions.md), [child sessions](https://github.com/huypl53/ppi/blob/master/docs/reference/child-sessions.md), [packages](https://github.com/huypl53/ppi/blob/master/docs/reference/packages.md) and the [audit](https://github.com/huypl53/ppi/blob/master/docs/reference/audit.md).

Contributors and coding agents start with [AGENTS.md](https://github.com/huypl53/ppi/blob/master/AGENTS.md). `uv sync` prepares a checkout, `uv run ppi` runs it, and `uv tool install .` installs it.

[MIT License](https://github.com/huypl53/ppi/blob/master/LICENSE). Some texts and data come from pi, which has the same license.
