# Port pi's concepts, not its TypeScript runtime

Python cannot load pi's TypeScript extensions without a companion Node process. We keep pi's concepts, event names and event semantics, but expose them through a Python-style API (`register_tool`, `@pi.on("tool_call")`). Skills and prompt templates keep pi's file format so both agents can share them.

Functions and parameters have Python names, but messages, events and tool results are dictionaries with pi's field names (`toolCallId`, `isError`), because the session file, the SDK and extensions all share them.

## Considered Options

- **Node bridge that runs existing extensions**: rejected because it brings back the Node dependency and ties us to pi's internals, which defeats a lightweight port.
- **A new API only inspired by pi**: rejected because it discards semantics that pi has already proven, and makes porting existing extensions harder.

## Consequences

Existing pi packages must have their extension code rewritten in Python.

A few details differ from pi on purpose. The input that a `tool_call` handler changed is checked again, after each handler, so that a permission gate sees exactly what will run. A gate that returns something it should not blocks the call. A cancelled run gives tools and handlers two seconds, and a built-in change to a file that has begun five more. Then it goes on without them, while pi waits for them. `input` handlers see a queued message when it is its turn, and not when it is queued, so that Ctrl-C can end them like all others. `ctx.abort()` and an interrupt leave the messages that extensions sent in the queue, and never start a run of their own. The replacement of a tool result must keep its `toolCallId`, and `context` handlers can neither see nor add system messages. Whether a request is sent again depends on how the provider failed, and not on what a `message_end` handler made of the failed answer. A queued message that cannot be saved is queued again, where pi loses it. The tools that an extension turned off are on again when the session is continued, where pi restores them from the file: the session goes on with the tools and extensions that are loaded now. `exec` takes its timeout in seconds, and ends the program with all it started. The SDK leaves out an extension that does not load, but the command stops, as in pi. Pi's `ctx.sessionManager` is `ctx.session`, with only what extensions have needed so far: `id`, `file`, `name` and `get_branch()`. The command exits as soon as the session has closed, and does not wait for threads, tasks and `atexit` functions of extensions, because one that hangs would keep a script from going on.

Pi's `confirm` returns false when nobody answers. Ours returns `None`, as the other dialogs do, so that a permission gate can tell "no answer" from "no". As in pi, Ctrl-C closes only the dialog, and the run goes on. All dialogs of a session wait in one line, where pi stacks them, and one closes when the run or the command that opened it ends. A dialog is answered with a line of text, and not with one key: "yes" cannot be given by accident with a key that was meant for a message. The time limit and the signal that pi's dialogs take are not there, because `asyncio.timeout()` does the same. A command of an extension can be stopped with Ctrl-C, and has a signal of its own. `ppi -p "/command"` waits for the answer to what the command sent, and ends with status 1 if the command failed.

A flag takes its value as the extension declared it. Pi guesses it before the extensions have loaded, so a word after a flag that takes no value is lost there. Two extensions cannot register one flag with different types, and a flag can only be registered while the extension loads, because no value could reach it later. Options of `ppi` cannot be shortened, as in pi, because a shortened one could be the flag of an extension.

JSON mode ends with status 1 if the answer failed, where pi reports success, so that a program that started the agent notices. `--tools` with a name that no tool has is an error, because pi's silence would hide a typo. `--append-system-prompt` takes only text, because a text that happens to be the name of a file should not be replaced by its contents.
