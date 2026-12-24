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
