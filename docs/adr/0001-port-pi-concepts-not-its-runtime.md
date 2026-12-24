# Port pi's concepts, not its TypeScript runtime

Python cannot load pi's TypeScript extensions without a companion Node process. We keep pi's concepts, event names and event semantics, but expose them through a Python-style API (`register_tool`, `@pi.on("tool_call")`). Skills and prompt templates keep pi's file format so both agents can share them.

## Considered Options

- **Node bridge that runs existing extensions**: rejected because it brings back the Node dependency and ties us to pi's internals, which defeats a lightweight port.
- **A new API only inspired by pi**: rejected because it discards semantics that pi has already proven, and makes porting existing extensions harder.

## Consequences

Existing pi packages must have their extension code rewritten in Python.
