# A child session loads what its parent has loaded, or does not start

A sub-agent runs shell commands and changes files like its parent, so a permission gate of the parent must hold there too. But extensions keep state, and sharing instances would mix two conversations. So a child session calls the extension functions again, and gets the parent's last list of extensions and settings, its decision about the project and its values of flags. It does not look on disk for what is there by now: the model can delete or add files while the parent runs. If one extension on the list does not load, also one that the parent did without, there is no child session.

Its tools can only be a part of the tools that are active in the parent. A child cannot have children, and ends with its parent, because its dialogs and its gates rely on it.

Built-in extensions are left out. Sub-agents get neither the todo list nor sub-agents of their own, and hiding only the tools would leave the event handlers.

## Considered Options

- **Finding extensions on disk again**, as a reload does: rejected because a deleted gate would be missing without an error.
- **Going on without an extension that does not load**, as the SDK does for other sessions: rejected because a failure would then be a way around a gate.
- **A user by default**: rejected because a dialog has to say which agent asks. The creator passes a user interface, and without one there is no answer.

## Consequences

The code of an extension from a file is read again, so an edit since then counts in the child session. What an extension changed while it ran, such as a tool or a provider that it registered later, is not there. A built-in extension must not be a permission gate, or it would be missing in child sessions.
