# Packages in detail

What the guide on [packages](../packages.md) leaves out.

- A running session goes on with the packages that it started with, also with their skills, and `/reload` does not change that.
- Two packages that have a module or file of the same name cannot be installed together either. The environment that all share is in `~/.ppi/packages/`, and the virtual environment of your project is not touched.
- `ppi remove` works without network. If the other packages do not load either, it removes the package all the same, and you can go on with the next one.
- An interrupted change changes nothing either. Each one builds a new environment, and only uses it once all extensions in it can be imported. Old ones are deleted when no `ppi` runs in them any more.
- `ppi install` leaves the versions of the other packages as they are, if that is possible. `ppi update` gets the newest versions of all, or of one. A package with a version or a tag stays at that: install it again with another one to change it.
- If an extension of a package does not load, `ppi` stops, because it may be your permission gate. If an update of `ppi` does not fit a package any more, `ppi` says so, and `ppi update` or `ppi remove` still works.
- `packages` in `~/.ppi/settings.json` is the list, with the packages as you gave them. A relative path starts at `~/.ppi`. When you edit it, or `ppi` itself has changed, the next start prepares the environment again, which can need the network. If you only take out packages, the others stay as they are, also in their versions.
- What a package needs, and what it needs to be built, comes from PyPI, or from the index that you have configured for uv. A `target` or `prefix` for `uv pip` in that configuration is refused, because uv would install there.
- For a private repository, use `git:ssh://git@github.com/me/my-package` with a key in your SSH agent, or a credential helper of git. Nothing asks you for a password, and one in the address is refused, because it would be saved in the settings.

## In a package of your own

A package that depends on the distribution `ppi` instead of `ppi-agent` is not installed: that is another project with files of the same names.

The directories of skills and prompt templates need no `__init__.py`, and `ppi` finds the files without importing your code. If names are equal, those of the project and of the user win, and then the package that comes first in the list.

`hatchling`, `uv_build` and others put such files into the distribution. `setuptools` does so only if you ask for it: `[tool.setuptools.package-data]` with `my_package = ["skills/**", "prompts/**"]`.

The extensions of a package load after yours and those of the project, [before the built-in ones](extensions.md#where-they-are-found).
