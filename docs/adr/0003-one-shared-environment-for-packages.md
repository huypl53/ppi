# One shared environment for all packages

Pi installs packages with separate module roots, so two packages can use different versions of one dependency. A Python process cannot do that reliably. All packages are therefore resolved together by `uv` into one environment managed by the agent. A dependency conflict fails at install time and leaves the previous environment untouched.

## Considered Options

- **One subprocess per package**: rejected because extensions need in-process access to events and mutable tool input, and an RPC layer is not lightweight.
- **Installing into the agent's own environment with no joint resolution**: rejected because a later install could silently break the agent or another package.
- **Adding the managed environment to the running process's import path**: rejected after testing. A compiled dependency failed to load across Python versions, and the launcher's library versions silently overrode a package's pins.

## Consequences

- `ppi` is a launcher that replaces itself with the managed environment's Python.
- The full set of packages is resolved on every change, because installing one at a time broke an earlier package without an error.
- The managed environment serves only the command-line interface. A library cannot replace its host process, so SDK applications install packages in their own environment.
- `packages` in `~/.ppi/settings.json` says what is installed. Each environment records the agent and the packages it was made for. If they do not match at a start, it is made again, so an edited list, an updated agent and a crash between two steps need no code of their own. Without packages, `ppi` runs where it is installed.
- The agent is copied into the environment from its installed files, not from an index. That works without network and for every way to install it. A development checkout is installed as a reference to its source, and the copy refers to the same source.
- The environment uses the Python that `ppi` was installed with at that time. It stays in use when `ppi` moves to another Python.
- A package that is missing or does not load stops the command, because it may be a permission gate.
- Only the extensions of the listed packages load, in the order of the list, and not those of their dependencies.
- A package declares its skills and prompt templates as entry points as well, in the groups `ppi.skills` and `ppi.prompts`. The value names a directory inside of a Python package, such as `my_package.skills`. Every build tool supports that, it also works for a working copy, whose files are not listed in the environment, and nothing has to be imported to find the files.
- An SDK application names distributions, `packages=["my-package"]`, and not entry points. So a package can provide other things later without a change in the applications.
- A source has a prefix, `pypi:` or `git:`, as in pi. Without one it is a path, so a typing mistake in a path never installs a stranger's package.
- An address with a password or token is refused. The settings file may be shared, and git has better places.
- The versions of the last environment are preferred, and packages from git stay at their commit. Only `ppi update`, or installing the package again, gets newer ones.
- Taking out packages does not resolve anything. The new environment is a copy of the current one, with links to the same files, without what the others do not need. So it needs neither network nor a cache, and nothing else gets another version. A start never goes back to an older environment that happens to fit, because an update can be a security fix.
- An installer overwrites files of the same name without an error, and then a permission gate or a part of the agent is gone. So the file lists of all distributions, and the modules of working copies, are compared before anything is imported there. Commands, documentation and tests are left out: many packages have them under the same names, and no extension depends on them. Of a working copy whose whole project is on the path, as with hatchling and a flat layout, only the module with the name of the distribution counts. The module that an entry point for ppi names always counts, and so do `ppi` and `ppi_launcher`. It is better to miss an unlikely conflict than to refuse a package that works. For the same reason a removal does not compare them again.
- A process holds a shared lock on the environment that it runs in, and an environment is deleted only if nobody holds one. A lock ends with its process, also after a crash. So the files of a package, such as a skill that the model reads late, stay as they were for a running session.
- `ppi remove` saves the shorter list also if the rest cannot be built, but only if the packages did not load before either. Otherwise the user could not get rid of two packages that both do not fit a new version of the agent.
- What builds and checks an environment runs without a terminal, in a session of its own. It cannot write control characters there or wait for an answer, and an interrupt ends all of it.
