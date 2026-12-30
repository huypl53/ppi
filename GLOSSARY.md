# Pi Python Port

A lightweight Python port of the pi coding agent, built to be extended through Python extensions and packages.

## Language

**Pi**:
The original TypeScript coding agent that this project ports.
_Avoid_: Upstream, the original

**Extension**:
A code module that registers tools, commands and event handlers with the agent.
_Avoid_: Plugin, hook, addon

**Built-in Extension**:
An **Extension** that ships with the agent, is off until the user turns it on, and uses only the public API.
_Avoid_: Core feature, module

**Extended Tool**:
A tool whose declaration an **Extension** has added optional arguments to with `extend_tool`, whoever registered it. The model may send them and `tool_call` handlers see them, but the function of the tool does not. Registering a tool of the same name again does not extend it: the first one wins.
_Avoid_: Wrapped tool, overridden tool, patched tool

**Todo List**:
The steps of longer work that the model keeps with the **Built-in Extension** `todo`. It belongs to one **Session**.
_Avoid_: Task list, plan, checklist

**Reminder**:
A **Custom Message** of the extension `todo` that tells the model it has forgotten to make, update or finish its **Todo List**.
_Avoid_: Nudge, warning, notification

**Background Job**:
A command that `bash` has started with `background`, from the **Built-in Extension** of that name. It runs on while the agent works or waits, has a number, and ends with the **Session** at the latest.
_Avoid_: Task, background process, daemon

**Loop Guard**:
The **Built-in Extension** `loop_guard`. It blocks a tool call that repeats the one before it with the same input and the same result, and stops the run if the model keeps repeating it.
_Avoid_: Loop detection, repetition guard, watchdog

**Check**:
A command of the settings that the **Built-in Extension** `check` runs on a file right after `edit` or `write` changed it, such as a linter. What it says is added to the result of the change.
_Avoid_: Lint, validation, fix

**Sub-agent**:
An agent that another agent starts for one task. It has its own context and its own **Session**.
_Avoid_: Child process, worker, thread

**Follow-up**:
Another task for a **Sub-agent** that has ended, as the next message of its own conversation. It is no **Follow-up Message**, which waits in a queue.
_Avoid_: Continuation, resume, reply

**Agent File**:
A Markdown file that describes a kind of **Sub-agent**: its name, when to use it, its instructions, and optionally its tools, model, **Thinking Level** and **Image Model**, whether it always runs in the background, and how many **Follow-ups** it can have.
_Avoid_: Profile, persona, role

**Child Session**:
A **Session** that an **Extension** or an application starts from another one for a part of the work. It has new instances of the parent's **Extensions** from the same code, but of the **Built-in Extensions** only `check`, `loop_guard`, `fallback` and `presets`, and a conversation of its own. A **Sub-agent** works in one. Its creator can pass **Child Options** to it.
_Avoid_: Fork, subsession, nested session

**Child Options**:
A mapping that fits in JSON, which the creator of a **Child Session** passes with `create_child_session(options=...)`. Every **Extension** of the child session reads the same copy with `pi.child_options`; elsewhere that is empty. An **Extension** that does not know a key ignores it.
_Avoid_: Handoff, context, metadata, settings

**Package**:
The unit of installation and sharing. It bundles **Extensions**, **Skills** and **Prompt Templates**.
_Avoid_: Plugin, bundle

**Source**:
Where a **Package** comes from, as the user writes it: `pypi:NAME`, `git:ADDRESS` or a path.
_Avoid_: Origin, spec, specifier

**Managed Environment**:
The Python environment in the agent's own directory that holds the agent and all installed **Packages**. The command runs in it once there is a **Package**.
_Avoid_: Virtual environment, sandbox

**Provider**:
A service that answers requests to its models, with its own address and API key. It is built in, or comes from the settings or an **Extension**.
_Avoid_: Vendor, backend

**Completion**:
A request to a model that an **Extension** makes itself, and that is not part of the conversation.
_Avoid_: Side call, sub-request

**Session**:
The persisted record of one conversation, holding **Entries** arranged as a tree. It is the only execution record the agent keeps.
_Avoid_: Trace, log, history, transcript

**Entry**:
One immutable record in a **Session**, linked to its parent **Entry**. A message is one kind of **Entry**.
_Avoid_: Event, line

**Audit Entry**:
An **Entry** that `ppi` itself adds to tell what an **Extension** changed, blocked or did in the name of the user, what the user answered in a **Dialog**, or how a run was stopped or a request repeated. The model never gets it. It explains what happened, and does not prove it.
_Avoid_: Log, trace, audit log

**Retry**:
Sending a request again because the provider failed for now, or because its answer had neither text nor a tool call. The failed answer stays in the **Session** as an **Entry**, and is left out of the context. How often, and after how long, is set in the settings under `retry`, as in pi.
_Avoid_: Resend, reconnect

**Fallback**:
Going on with the next model of a list that the user gives, after the present one failed for now and no **Retry** is left. The **Built-in Extension** `fallback` does it. A wrong key, a refused request and an interrupt are not a Fallback. A model whose key is missing is left out with a warning.
_Avoid_: Failover, switching, rerouting

**Context Usage**:
How much of the model's context window the conversation takes now: the last count of the provider, and an estimate of what came later. It decides when a **Compaction** happens. The usage of a **Session** is something else: all tokens and costs so far, also those of **Sub-agents**.
_Avoid_: Context size, fill level

**Compaction**:
Replacing the older part of a conversation with a summary in what the model gets. The **Session** keeps all **Entries**, and a new one holds the summary and names the first that is kept, and the message of the user that it keeps word for word when the cut falls inside a turn.
_Avoid_: Truncation, pruning, compression

**Fork**:
A new **Session** that starts with a copy of another one, whole or up to a chosen message of the user, and names it as its parent.
_Avoid_: Branch, clone

**Import**:
Copying a session file of **Pi** into the agent's own directory, to continue the copy.
_Avoid_: Open, convert

**Project Trust**:
The user's approval for the agent to load **Extensions**, settings, **Skills**, **Prompt Templates** and **Agent Files** supplied by a project directory. **Instructions** need none, except as a link to a file outside of their repository.
_Avoid_: Permission, sandbox

**Instructions**:
Text that the model gets with every request, from the `AGENTS.md` or `CLAUDE.md` files of the user, the current directory and those above it.
_Avoid_: Context file, rules, memory

**Skill**:
Directions for one kind of task, in a directory with a `SKILL.md`. The model knows its name and description, and reads the rest when a task calls for it.
_Avoid_: Instructions, tool, recipe

**Prompt Template**:
A Markdown file that becomes a **Command**, which sends its text with the user's arguments filled in.
_Avoid_: Prompt, macro, snippet

**Resource**:
A file that `ppi` finds in one of its directories: the settings, an **Extension**, a **Skill**, a **Prompt Template**, an **Agent File** or **Instructions**.
_Avoid_: Asset, config file

**Reload**:
Loading the settings, **Extensions**, **Instructions**, **Skills** and **Prompt Templates** again in a running **Session**, to pick up edits. The conversation goes on with new instances of the **Extensions**.
_Avoid_: Restart, refresh

**Thinking Level**:
How much a model is asked to think before it answers, from `off` to `max`. A **Session** records the one that the model really got. A model **takes** the levels that it really gets; the others become the next higher one that it takes.
_Avoid_: Effort, reasoning level, budget

**Preset**:
A model and a **Thinking Level**, and optionally an **Image Model**, that are switched to together, with a name in the settings. The **Built-in Extension** `presets` applies one.
_Avoid_: Profile, mode, configuration

**Image Model**:
Whether the main model reads the images of a conversation itself (`imageModel: "main"`), as the **Preset** in use says, or none when the **Preset** names none. Which models read images is declared in the settings, not found out. A **Child Session** gets it from its parent, unless its creator chooses one with **Child Options**, as an **Agent File** does with `imageModel`. Another model that reads images is a **Sub-agent**, not a tool.
_Avoid_: Vision model, reader, captioner

**Steering Message**:
A message sent while the agent works, which the model gets before its next answer.
_Avoid_: Interrupt, interjection

**Custom Message**:
A message from an **Extension**, which the model reads as if the user had sent it. A user interface may hide it. The summaries and shell commands in a session of pi count as such messages too.
_Avoid_: Extension message, system message, note

**Command**:
What the user starts by typing its name after a slash. One that belongs to `ppi` itself or to an **Extension** runs at once, without the model. That of a **Skill** or a **Prompt Template** sends its text as a message.
_Avoid_: Slash text, action, shortcut

**Flag**:
A command-line option that an **Extension** adds to `ppi`. The user sets it for one run.
_Avoid_: Setting, parameter

**Dialog**:
A question to the user, of an **Extension** or of `ppi` itself: a choice, yes or no, or a line of text.
_Avoid_: Prompt, popup, modal

**No Answer**:
The outcome of a **Dialog** that nobody answered, because there is no user, the user closed it, or the run ended. It is neither yes nor no.
_Avoid_: Cancelled, refused, denied

**Follow-up Message**:
A message sent while the agent works, which waits until the agent would otherwise stop.
_Avoid_: Next prompt, pending prompt

**Stashed Draft**:
A message that the user began and put aside with Ctrl-S in the terminal, with the place of the cursor, to write something else first. Ctrl-S in an empty editor brings back the last one, and `/stash` one of them. The drafts belong to the running `ppi` only: they are not sent, not saved in a **Session**, and lost when `ppi` ends.
_Avoid_: Queue, saved message, clipboard
