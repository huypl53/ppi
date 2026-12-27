# A child session runs the code that its parent runs, or does not start

A sub-agent runs shell commands and changes files like its parent, so a permission gate of the parent must hold there too. But extensions keep state, and sharing instances would mix two conversations. So a child session calls the extension functions again, and gets the parent's extensions and settings, its decision about the project, its values of flags, and its instructions, skills and prompt templates as it loaded them.

The model can change files while the parent runs, also those of a gate, and then delegate. So the code of an extension from a file is kept when it is loaded, with its helper modules, and with the ones that it looked for in vain. The child session runs the kept code. An edit neither weakens nor blocks it, as in the parent, which goes on with what it has loaded until a reload. A helper module that the parent has not imported so far is refused: nobody can tell whether it is still the same. The refusal is no `ImportError`, which a gate may take for "there are no rules", and a `tool_call` handler that hides it blocks the call all the same. The code of packages stays in the process anyway, and a running `ppi` keeps its environment when packages are updated or removed. The audit names the version and the hashes of a package from when it was first loaded, because that is the code that runs.

The same code can still do less. So there is no child session if an extension did not load in the parent, or fails to load or to start in the child session. Then the two are compared, before the child session does anything:

- **Handlers.** No extension may have fewer handlers than in the parent, for each event whose handlers can prevent or change something: `tool_call` is a gate, `tool_result`, `message_end`, `context` and `before_provider_request` can take out secrets, `input` and `before_agent_start` can refuse or add rules, and `session_before_compact` can prevent that a model gets the conversation. Events that are only for information are left out: a status line may depend on `ctx.has_ui`, and a child session often has no user.
- **Tools.** A tool must belong to the same extension as the one of that name in the parent. Otherwise a sandboxed `bash` could become that of the core. The one exception is the `bash` of `builtin:background`, which runs a command as the core does and only adds an input. It is named in the code, because `ppi` cannot tell a wrapper from a sandbox. A tool that is missing altogether only makes the child session less able.
- **The provider of the model.** Its address, key, protocol and whether an extension streams the replies must be the same. Otherwise requests could go around a proxy that the parent uses.

Its tools can only be a part of the tools that are active in the parent. A child cannot have children, and ends with its parent, because its dialogs and its gates rely on it.

Of the built-in extensions, a child session gets those that serve the work: `check`, `loop_guard` and `fallback`, if the parent has loaded them, however they were turned on. The user wants them for the work, and a sub-agent does a part of it. The comparison counts for them as for any other. The rest belong to the conversation with the user and are left out. So none of those needs to know whether it runs in a child session. Sub-agents get neither the todo list nor sub-agents of their own, and hiding only the tools would leave the event handlers. The three are named in the code, so a new built-in extension stays out until somebody decides otherwise. `presets` stays out because its mode is state of the parent.

## Considered Options

- **Reading the files again**: rejected because an edited gate would count at once.
- **Refusing if a file has changed since**, by its hash: rejected because then each edit of an extension stops all sub-agents until a reload, and the code is there anyway.
- **Going on without an extension that does not load**, as the SDK does for other sessions: rejected because a failure would then be a way around a gate.
- **A user by default**: rejected because a dialog has to say which agent asks. The creator passes a user interface, and without one there is no answer.

- **One lock for `sequential` tools** in the parent and all its child sessions: rejected because the call that waits for a child session lasts as long as the child, so a tool in the child would wait for ever. An exception for such calls would need a lock that knows who waits for whom, and that an interrupt can break. `sequential` holds within one reply.

## Consequences

The parent and a child session have the same time to stop, so the parent would give up first, and a file could still change after that. So, while a tool, a handler or a command still runs, it waits for all its child sessions that are already stopping, also those that are only being created. It does not ask which of them the tool uses: a tool can keep one for later calls, and the wait is limited anyway. These limit their time themselves, and the parent has a limit of its own. After a second interrupt it waits only until their run or creation is over, which takes longer than usual only if a change to a file has begun.

An extension that registers handlers or replaces tools later, for example in a command, prevents child sessions until the next reload. The comparison counts handlers and does not look into them: one that has only remembered that a mode is on is not noticed, and has to pass that on itself. What an extension reads from other files, or imports by other means than `import` and `importlib.import_module`, is read again. The comparison is made when the child session starts and reloads, so what the parent registers after that does not count. It looks at the provider of the first model only, and not at one that `fallback` or another extension switches to later.

A built-in extension that child sessions do not get must not be a permission gate, or it would be missing there.
