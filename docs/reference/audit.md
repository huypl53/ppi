# Audit

What the model asked for and what really happened can differ, because extensions can change almost everything. So the session file also holds entries that tell what extensions did and what you approved. They have the type `custom` and the `customType` `ppi.audit`. The model never gets them, and pi keeps them and ignores them.

The entries are in the order in which things happened. A change counts once the handler has returned, so it comes after what the handler asked you. With [jq](https://jqlang.org), you can read them from [the file of a session](../first-use.md#go-on-later), here `session.jsonl`:

```sh
# Everything, in order: when, what, which extension and which tool call
jq -c 'select(.type == "custom" and .customType == "ppi.audit") | [.timestamp, .data.kind, .data.extension, .data.toolCallId]' session.jsonl
# The input that really ran, where an extension had changed it
jq -c 'select(.customType == "ppi.audit" and .data.kind == "changed_input_ran") | .data | [.toolCallId, .changedBy, .input]' session.jsonl
# The calls that an extension blocked
jq -c 'select(.customType == "ppi.audit" and .data.kind == "tool_blocked") | .data | [.extension, .toolCallId, .toolName]' session.jsonl
# What extensions asked you, and what you answered
jq -c 'select(.customType == "ppi.audit" and .data.kind == "dialog") | .data | [.extension, .title, .message, .outcome, .answer]' session.jsonl
# The handlers that failed
jq -c 'select(.customType == "ppi.audit" and .data.kind == "handler_failed") | .data | [.extension, .channel // .event // .command, .error]' session.jsonl
# The code of the extensions, each time they were loaded
jq -c 'select(.customType == "ppi.audit" and .data.kind == "extensions_loaded") | .data.extensions[] | [.name, .version, .sha256]' session.jsonl
```

The `data` of each entry has a `kind`. What an extension did also has the `extension`, and what it was doing: the `event` it handled, its `command`, or the `channel` of the event bus. A handler on the event bus also has what the sender was doing. If it was about a tool call, the entry has the `toolCallId` and the `toolName`. With some providers these IDs can repeat after a compaction, so go by the order as well. If the `extension` is missing where you expect one, `ppi` could not tell who it was: that is so for a thread that an extension started.

The file starts with your first prompt. If you open a new session, answer a command of an extension and leave, there is no file, and so no record of the answer. In a session that you continue, which extensions were loaded, also by `/reload`, and what they do when they start and end is only saved once something else is, so that looking at an old session does not change it. An answer that you give to a command is saved at once.

| `kind` | What happened | Other fields |
| --- | --- | --- |
| `extensions_loaded` | From here on, exactly these extensions were active: the session was created or continued, or a reload replaced all earlier ones. It comes before their `session_start`. | `reason` with `startup`, `reload`, or `new` or `resume` if the user came from another session with that command, `ppi` with the version, `extensions` with the `name`, `source`, `version` and `sha256` of each |
| `extensions_removed` | A reload failed or was stopped. From here on no extension was active, and so no permission gate, and `ppi` sent nothing to the model until the next `extensions_loaded`. If a reload changes nothing, because the settings cannot be used, there is no entry. | `error` with the type of the exception, `extension` if one did not load |
| `tool_input_changed` | An extension changed the input of a call. | |
| `changed_input_ran` | The call was about to run, with this input. It is saved before the tool starts. Its result tells whether it ran: an interrupt or an error, such as a full disk, can still come first. If a changed call has no such entry, it did not run. | `changedBy` with the extensions, `input` |
| `tool_blocked` | An extension blocked a call, or its handler failed, which also blocks it. The result of the call has the reason. | |
| `tool_result_patched` | An extension changed the result of a call. | |
| `message_replaced` | An extension replaced a message before it was saved: the next one in the file with this role and, if it is a result, this `toolCallId`. One with the role `custom` is an entry of the type `custom_message`, which has no role. | `role` |
| `input_rewritten`, `input_handled` | An extension changed what you wrote, or took care of it, so the agent did not see it. | |
| `context_changed`, `request_changed`, `system_prompt_changed` | An extension changed what the model gets, but not the session. The first two come once for each request. | |
| `user_message_sent` | An extension wrote the message of the user that is the entry with this ID. One without this came from you, the application or the parent. | `entryId` |
| `model_changed` | An extension chose the model in the next entry, or the parent did, if `by` is `parent`. | `by` |
| `thinking_level_changed` | An extension chose the level of thinking in the next entry, or the parent did, if `by` is `parent`. | `by` |
| `active_tools_changed` | An extension turned tools on or off. | `tools` with all that are on now |
| `compaction_requested` | An extension, or the parent, asked for the compaction that follows, or for the summary that failed if a `usage` entry follows. | `instructions`, or `isTextOmitted` if they may quote what another handler takes out, `by` |
| `compaction_cancelled`, `summary_replaced` | An extension prevented a compaction, or wrote the summary. | |
| `summary_instructed` | An extension said what matters in the summary of the compaction that follows, or in the one that failed if a `usage` entry follows. | `instructions`, or `isTextOmitted` as for `compaction_requested` |
| `handler_failed` | A handler or command of an extension failed. For `tool_result` and `message_end`, a `CancelledError` says that it did not finish after an interrupt, so the result or message was saved without its change. | `error` with the type of the exception |
| `dialog` | An extension asked you something. | `dialog` with `confirm`, `select` or `input`, the texts it showed, `outcome`, `answer` |
| `run_aborted` | The run was stopped, by the `extension` if there is one, by the parent if `by` is `parent` in a [child session](child-sessions.md), by the failure of `ppi` or an application if there is an `error`, and otherwise by you, the application or a thread of an extension. | `error`, `by` |
| `request_retried` | A request was sent again. It comes right before that. | `request` with `answer` or `summary`, `cause` with `failed` or `overflow`, `attempt` |

The `outcome` of a dialog tells an answer from none:

- `answered`: the `answer` is what you chose or typed, or `true` or `false` for yes or no.
- `dismissed`: you closed it without an answer.
- `ended`: the run, the command or the session ended first. You may not have seen it yet.
- `withdrawn`: the extension stopped waiting. You may not have seen it yet.
- `no_user`: nobody was there to ask, as with `ppi -p`.
- `failed`: the application could not show it, or gave an answer that is none.

A [child session](child-sessions.md) has a record of its own, in its own file. What its extensions do is only there, and so is what they ask you, also if the question reaches you through the parent. If an extension of the parent stops the child, or the parent ends, the `run_aborted` of the child has `by` with `parent`, and no tool call, because that call is not in this file: look at the parent's.

**The entries do not hold what an extension took out, unless you [turn that on](#what-an-extension-changed), and with two exceptions.** They only say that a result, a message, your input or the context was changed. The type of an exception is there, but not its text. An extension that is about to remove a secret may quote it in a question, so the texts of dialogs from handlers of `input`, `before_agent_start`, `context`, `before_provider_request`, `tool_result`, `message_start`, `message_update`, `message_end`, `tool_execution_update` and `tool_execution_end` are left out. A tool can return what you answered, so the texts of its dialogs are left out too if any loaded extension handles `tool_result` or `message_end`. Such an entry has `isTextOmitted`, a yes or no, and for `select` the number of the option as `choice`. The exceptions are:

- A handler lets a task ask that was started elsewhere, for example while the extension loaded. `ppi` cannot tell then what the question is about, and records its text.
- A `tool_call` handler quotes the input of a call in its question, and an extension that comes later removes something from that input. What you approved is recorded as you saw it.

**A session can still contain secrets.** Dialogs of commands and all others are recorded with their title, message, options and answer, also what you type, so an extension must not ask for a password with `input`. A tool input that an extension changed is recorded with the secrets that it put in.

The `sha256` tells whether the code was the same. What it covers depends on the extension:

- A file: the file, as `shasum -a 256` prints it. Other modules that it imports do not count, also not helper modules next to it, so put an extension with helpers in a directory.
- A directory with an `__init__.py`: all `.py` files in it and in its subdirectories. It is the hash of the list that `sha256sum` prints for them, sorted by path.
- A package: the same for the outermost Python package with the extension, but not its other files or its dependencies.
- A built-in extension: its own file or directory. The version is that of `ppi`.
- A function or another object that an application passes: the file that defines the function or the type of the object.

It is `null` if there is no file to read. What links to other directories lead to is covered only if the extension had imported it from there.

For an extension from a file or a directory, it is the hash of the code that runs, also in a child session after the file was edited. Other files are read right after loading, and those of a package only the first time, because `ppi` runs the same code of it until it ends.

An extension that could not be loaded is reported, but is not in the list. Nor does the session tell whether you trust the project: the list has the extensions in its `.ppi`, or not.

**The record explains what happened, but it does not prove it.** Extensions run with the same rights as `ppi`, and can change the file or keep silent about what they do. The same is true for anybody who can write to your files.

If an entry cannot be saved, for example because the disk is full, the run ends with that error like for a message, and no more tools start. If it was your answer to a dialog, the extension gets none.

## What an extension changed

With `"auditChanges": true` in your settings, in those of a trusted project or in `settings=` of the SDK, the entries also hold what was changed. It is off by default. **The file then holds what an extension took out, so also a secret that it removed.** Turn it on to check what your extensions do, and do not share such a file.

The entries of the kinds `tool_result_patched`, `message_replaced`, `tool_input_changed`, `input_rewritten`, `system_prompt_changed`, `context_changed` and `request_changed` then have a `change`. It is a list with a part for each place that differs from what the handler got:

```json
[
  {"path": ["messages", 0, "content", 0, "text"], "sameAs": {"entryId": "1f0c2a9b", "part": 0}},
  {"path": ["messages", 2, "content", 0, "text"], "line": 7, "before": "password: hunter2", "after": "password: [gone]"},
  {"path": ["messages", 4, "content", 1], "after": {"type": "text", "text": "[note] open items: 3"}}
]
```

- `path`: the keys and numbers that lead to the place, from zero. The numbers are those after the change. If something was removed, the last one is that before it.
- `before` and `after`: without `before` it was added, and without `after` it was removed. Something that moved in a list was removed and added.
- `line`: in a text of several lines, `before` and `after` have only the lines from the first to the last that differ, and this is the number of the first, from one.
- `sameAs`: the extension has made the same change before. The `before`, `after` and `line` are in that part, counted from zero, of the `change` of that entry. It comes earlier on the same branch, and never refers to another one itself.

An image is not saved again. In place of its base64 there is a text with its type, its size and the `sha256` of the image.

If a value is nested hundreds of levels deep, the entry has no `change`.

The model never gets this, and `ctx.session.get_branch()` leaves it out, so other extensions do not get it from there. [`/trace`](built-in-extensions.md#trace) shows it, with the texts in place of each `sameAs`, when you open the entry.

A program that embeds `ppi` reads it with [`session.get_branch()`](../sdk.md), also with `persist=False`, for example for a log of its own. A child session that the program creates has it too. One that an extension creates, such as a sub-agent, does not, or that extension could read there what another one took out.
