# Packages

A package bundles extensions, skills and prompt templates for others, or for yourself on another machine.

**A package runs with full access to your system, that is with all the rights of your user account.** Code of it, and of what it needs to be built, can run already while it is installed, then `ppi install` imports its extensions to check them, and they run whenever `ppi` starts. Its skills tell the model what to do. The same is true for all its dependencies. So read it before you install it, and look twice at the name.

## Use one

This repository has [a small package](../examples/ppi-dependency-check) that tells whether the virtual environment of a project fits the `project.dependencies` in its `pyproject.toml`. Extras and dependency groups are not checked. Install it from the directory where you [cloned `ppi`](../README.md#start):

```sh
ppi install ./ppi/examples/ppi-dependency-check
ppi list
```

**Start `ppi` again after a change.** In a project with a `pyproject.toml` and a `.venv`, type its command, which answers without the model, and then its prompt template, which starts some work:

```text
/deps
/upgrade httpx
```

The other sources, and the other commands:

```sh
ppi install pypi:my-package            # or pypi:my-package==1.2.0
ppi install git:https://github.com/me/another@v1
ppi update                             # or ppi update pypi:my-package
ppi remove pypi:my-package
```

`ppi update` and `ppi remove` take the package as `ppi list` shows it.

All packages share one environment, together with the libraries of `ppi`. If two of them need different versions of a library, the second is not installed, `ppi` names both, and nothing changes. [More about that](reference/packages.md).

## Write one

A package is a standard Python distribution. This is the whole one from above:

```text
ppi-dependency-check/
├── pyproject.toml
└── src/ppi_dependency_check/
    ├── __init__.py
    ├── prompts/upgrade.md
    └── skills/add-dependency/SKILL.md
```

Entry points in `pyproject.toml` name what it provides:

```toml
[project]
name = "ppi-dependency-check"
version = "0.1.0"
description = "A package for ppi: does the environment of a project fit its pyproject.toml?"
requires-python = ">=3.12"
dependencies = ["packaging>=24"]

[project.entry-points."ppi.extensions"]
dependency-check = "ppi_dependency_check:extension"

[project.entry-points."ppi.skills"]
dependency-check = "ppi_dependency_check.skills"

[project.entry-points."ppi.prompts"]
dependency-check = "ppi_dependency_check.prompts"

[build-system]
requires = ["uv_build>=0.9.26,<1"]
build-backend = "uv_build"
```

- An [extension](extensions.md) names its function. There can be several.
- [Skills and prompt templates](reference/guidance.md) name a directory inside of your Python package, with a dot instead of the slash. The names on the left do not matter there.
- Each part is optional.
- Give your Python package a name that no other has, because all packages share one directory for their modules.
- You import `ppi`, but the distribution is called `ppi-agent`. If you need a certain version of it, write `"ppi-agent>=0.1"` into `dependencies`. `ppi install` takes the `ppi` that runs for it. Other tools, such as `uv sync`, find it only once it is published.

`ppi install ./my-package` installs your working copy. It stays where it is, and edits apply when `ppi` starts next. Install it again after you change its entry points or dependencies.

To share it, push it to a git repository, or publish it on PyPI with `uv build` and `uv publish`.
