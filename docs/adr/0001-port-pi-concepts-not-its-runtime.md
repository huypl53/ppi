# Port pi's concepts, not its TypeScript runtime

Python cannot load pi's TypeScript extensions without a companion Node process. We keep pi's concepts, event names and event semantics, but expose them through a Python-style API (`register_tool`, `@pi.on("tool_call")`). Skills and prompt templates keep pi's file format so both agents can share them.

Functions and parameters have Python names, but messages, events and tool results are dictionaries with pi's field names (`toolCallId`, `isError`), because the session file, the SDK and extensions all share them.

## Considered Options

- **Node bridge that runs existing extensions**: rejected because it brings back the Node dependency and ties us to pi's internals, which defeats a lightweight port.
- **A new API only inspired by pi**: rejected because it discards semantics that pi has already proven, and makes porting existing extensions harder.

## Consequences

Existing pi packages must have their extension code rewritten in Python.

A few details differ from pi on purpose. The input that a `tool_call` handler changed is checked again, after each handler, so that a permission gate sees exactly what will run. A gate that returns something it should not blocks the call. A cancelled run gives tools and handlers two seconds, and a built-in change to a file that has begun five more. Then it goes on without them, while pi waits for them. The SDK leaves out an extension that does not load, but the command stops, as in pi.
