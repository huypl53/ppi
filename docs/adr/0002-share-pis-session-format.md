# Share pi's session format

Sessions use pi's JSONL v3 format as written by pi 1.11.0, so pi can open files we write and we can read files pi writes. The session is the only execution record: we considered a separate span trace file and dropped it, because the need is a faithful record like pi's, which already carries the system prompt, tool declarations, messages and usage.

## Consequences

- Entry types we do not understand must survive a read and write unchanged.
- We cannot add new entry types freely. Extension data goes in `custom` entries.
- Sessions live in our own directory, `~/.ppi/sessions/`, with pi's folder and file names. Unlike pi, we let only the owner read them. Pi's sessions are imported as copies, never modified in place.
- We only append to files in that directory, one process at a time, under a lock. Pi does not know the lock, so we also refuse to append to a file that has changed since we opened it.
- Where pi quietly loses the beginning of a conversation because an entry in the middle is damaged, we refuse to continue the file. It can still be forked from before the damage. Unreadable lines at the end only cause a warning, and none if it is the one half line that a crash leaves.
- As in pi, a retry leaves the failed answer in the file, followed by a `context_edit` that takes it out of the context. If the wait is interrupted, an empty answer with the stop reason "aborted" follows. Pi writes nothing then, and its file does not show why the run ended.
- As in pi, a compaction adds an entry with the summary, the first entry that is kept, and the full prompt and tools, and changes nothing before it. When the context was full, the failed or cut-off answer and its `context_edit` come before that entry. The edit is written together with the summary or not at all, so a failed attempt leaves only its cost behind, in a `usage` entry of the kind `compaction`. The one exception is an interrupt, after which an empty "aborted" answer follows, as for a retry.
- Claude signs its thinking for the messages before it, and a summary replaces some of them. So kept answers are sent without their thinking. The file still has it.
- Pi's format does not show what extensions changed: a rewritten tool input runs while the session keeps the model's original. We record such changes in `custom` entries of type `ppi.audit`, which pi ignores. They explain what happened but do not prove it, because an extension can edit the file.
- An audit entry never holds what an extension took out, or redaction would be undone. So the text of an exception is left out, and that of a dialog too if it comes from a handler that sees what is not saved yet: its question may quote the secret. For a dialog of a tool, whose result can hold the answer, it is left out only if an extension could redact the result, because what the user approved is the point of the audit. The reason for a blocked call is only in the result of the call, where a `message_end` handler can still replace it.
- A changed input has two entries. The first says at once which extension changed it, so that the order of a change and an approval can be seen. The second holds the input, right before the tool starts, because until then another extension can still change or block it. The result of the call tells whether it ran.
- What cannot be recorded ends the run, like a message that cannot be saved, and no tool starts after that. An approval that cannot be recorded is not given to the extension.
- The entry about opening a session waits for the next one that is saved, and so does what extensions do on their own before that. An answer to a command does not wait, because the user approved something. Otherwise looking at an old session would make it the latest, and an imported copy that nobody used could not be told from others.
- `ctx.session.get_branch()` returns the audit as well, so that a package can show it. A compaction does not count it as part of the conversation.
