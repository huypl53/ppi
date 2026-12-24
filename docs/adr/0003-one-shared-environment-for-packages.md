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
