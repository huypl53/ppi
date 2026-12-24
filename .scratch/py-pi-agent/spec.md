# py-pi-agent v1

Status: ready-for-agent

## Problem Statement

I use pi every day and extend it with my own packages, but every extension has to be written in TypeScript and run on Node. I want to extend my coding agent in Python, with Python libraries. Pi itself is also far larger than what I need: MCP, code mode, virtual models, a full TUI and dozens of providers sit between me and the part I care about, which is the extension and package system.

Existing Python reimplementations do not advertise an equivalent of pi's extension system, and I do not want to lose the faithful session record that pi keeps.

## Solution

`py-pi-agent` (short command: `ppi`) is a small coding agent for the terminal, written in Python. It keeps pi's concepts, event names and event semantics, and exposes them through a Python-style API.

- The core is small: an agent loop, four tools, two provider APIs, sessions, and a basic terminal UI.
- The same agent is available as a stable Python SDK. The command-line interface is built on that SDK, so there is one code path.
- Everything else is added by an **Extension**, which can be a single Python file, or by a **Package**, which is a standard Python distribution installed with one command.
- Each **Session** is a JSONL file in pi's own format, so pi can open it and sessions from pi can be imported.

## User Stories

### Running the agent

1. As a user, I want to start an interactive conversation with `ppi`, so that I can work on the project in my current directory.
2. As a user, I want the full command `py-pi-agent` to behave the same as `ppi`, so that I can use whichever name does not clash on my machine.
3. As a user, I want the response streamed as it is generated, so that I can follow along without waiting.
4. As a user, I want to see each tool call and its outcome, so that I know what the agent did to my files.
5. As a user, I want to interrupt a running turn without ending the program, so that I can redirect the agent.
6. As a user, I want an interrupted turn to leave a valid session, so that I can continue afterwards.
7. As a script author, I want a print mode that takes a prompt, writes the answer to stdout and exits, so that I can use the agent in pipelines.
8. As a script author, I want a non-zero exit code on failure and diagnostics on stderr, so that scripts can detect problems and stdout stays clean.
9. As a user, I want built-in commands listed alongside commands from extensions, so that I can discover what is available.

### Using the SDK

10. As an application developer, I want to create, resume and close a session from Python, so that I can embed the agent.
11. As an application developer, I want to send a prompt and await its completion, so that I can use the result in my code.
12. As an application developer, I want to subscribe to events, so that I can stream output into my own interface.
13. As an application developer, I want to cancel a running prompt, so that my users stay in control.
14. As an application developer, I want to pass extensions as Python functions, so that I need no files on disk.
15. As an application developer, I want to answer extension dialogs from my own code, so that permission gates work in my interface.
16. As an application developer, I want nothing discovered or trusted unless I ask for it, so that embedding has no hidden behaviour.

### Models and providers

17. As a user, I want to use Anthropic models with an API key, so that I can work with Claude.
18. As a user, I want to use any OpenAI-compatible endpoint, so that I can use hosted services and local models.
19. As a user, I want to choose the model on the command line and in settings, so that I can set a default and override it.
20. As a user, I want to switch models in the middle of a session, so that I can move between a cheap and a strong model.
21. As a user, I want API keys read from the environment, so that they need not be stored in a project.
22. As a user, I want a clear message when a key is missing or a request is rejected, so that I can fix it.
23. As a user, I want transient provider failures retried, so that a brief outage does not end my work.
24. As an extension author, I want to register a provider, so that I can support services and login schemes the core leaves out.

### Built-in tools

25. As a user, I want the agent to read files, so that it can understand my project.
26. As a user, I want the agent to run shell commands with a timeout, so that it can build and test without hanging.
27. As a user, I want the agent to make exact text replacements in a file, so that edits are small and reviewable.
28. As a user, I want the agent to write files, so that it can create new ones.
29. As a user, I want long tool output truncated with a notice, so that it does not exhaust the context window.
30. As a user, I want an ambiguous or failed edit reported to the model without changing the file, so that it can correct itself.
31. As a user, I want concurrent edits to the same file applied one after another, so that none is lost.

### Writing extensions

32. As an extension author, I want to write an extension as one Python file with a single entry function, so that starting is trivial.
33. As an extension author, I want that entry function to be sync or async, so that I can do startup work such as fetching configuration.
34. As an extension author, I want to try a file with `-e`, so that I can test without installing it.
35. As an extension author, I want to define a tool as a typed Python function, so that its schema is generated for me.
36. As an extension author, I want to supply a raw JSON Schema instead, so that I can handle dynamic or unusual parameters.
37. As an extension author, I want invalid tool arguments rejected before my code runs, so that I need not validate them again.
38. As an extension author, I want an exception in my tool returned to the model as an error result, so that the agent can recover.
39. As an extension author, I want to report progress from a long-running tool, so that the user sees it is alive.
40. As an extension author, I want to register slash commands, so that users can trigger behaviour directly.
41. As an extension author, I want to register command-line flags, so that users can configure my extension at launch.
42. As an extension author, I want to block a tool call with a reason, so that I can build permission gates.
43. As an extension author, I want to change a tool call's input before it runs, so that I can adapt commands to the environment.
44. As an extension author, I want to change a tool result before the model sees it, so that I can redact or summarise it.
45. As an extension author, I want handlers chained in load order, each seeing earlier changes, so that extensions compose predictably.
46. As an extension author, I want to transform or handle user input before the agent sees it, so that I can add shorthand.
47. As an extension author, I want to add to the system prompt or inject a message before the agent starts, so that I can supply context.
48. As an extension author, I want to change the messages sent to the model without changing the session, so that I can manage context.
49. As an extension author, I want to inspect or change the provider request, so that I can debug or use provider-specific features.
50. As an extension author, I want to observe turns, messages and tool executions, so that I can build status displays and integrations.
51. As an extension author, I want to replace a built-in tool by registering the same name, so that I can run it remotely or in a sandbox.
52. As an extension author, I want to change the set of active tools, so that I can build modes such as read-only planning.
53. As an extension author, I want to send a message into the conversation, immediately or queued, so that background work can report back.
54. As an extension author, I want to store data in the session, so that my state survives a restart.
55. As an extension author, I want to notify, ask for a choice, a confirmation or text, and set a status, so that I can interact with the user.
56. As an extension author, I want to know whether a user is present, so that my extension behaves sensibly in print mode.
57. As an extension author, I want to run a subprocess through the API, so that cancellation and output capture are handled.
58. As an extension author, I want a cancellation signal, so that my work stops when the user interrupts.
59. As an extension author, I want a shared event bus, so that extensions can cooperate without importing each other.
60. As an extension author, I want to trigger compaction, abort or reload, so that I can automate the session lifecycle.
61. As an extension author, I want a shutdown event, so that I can release processes and connections.

### Extension safety and reload

62. As a user, I want a failing extension reported by name while the agent keeps running, so that one bug does not stop my work.
63. As a user, I want a tool blocked when a tool-call handler crashes, so that a broken permission gate fails safe.
64. As a user, I want extensions loaded automatically from my global directory, so that my own tools are always there.
65. As a user, I want extensions loaded from a project directory, so that a project can carry its own tools.
66. As a user, I want to approve a project before its extensions, settings, skills or prompt templates load, so that cloning a repository does not run its code.
67. As a user, I want that decision remembered, so that I am asked only once per project.
68. As a script author, I want print mode never to grant trust implicitly, so that automation is safe by default.
69. As an extension author, I want `/reload` to pick up edits to local extensions, so that I can iterate without losing the conversation.

### Packages

70. As a user, I want to install a package from PyPI, a git repository or a local path, so that I can use shared and private work.
71. As a user, I want to list, update and remove packages, so that I can manage what is installed.
72. As a user, I want a package's Python dependencies installed with it, so that I do not manage them by hand.
73. As a user, I want a dependency conflict to fail at install time and name the packages involved, so that I can decide what to do.
74. As a user, I want a failed install to leave my existing packages working, so that experimenting is safe.
75. As a user, I want package installation to leave my project's virtual environment alone, so that the agent does not disturb my work.
76. As a package author, I want to ship several extensions, skills and prompt templates together, so that users install one thing.
77. As a package author, I want to use standard Python packaging, so that I can build and publish with tools I know.
78. As a package author, I want to install my working copy from a local path and see code and skill edits after a restart, so that development is quick. A new entry point needs a reinstall.
79. As a user, I want to be told that a restart is needed after changing packages, so that I am not confused by old behaviour.

### Sessions

80. As a user, I want every conversation saved from my first message, so that a crash does not lose it.
81. As a user, I want the session to record the system prompt, tool declarations, messages, tool results, model changes and usage, so that I can see exactly what happened.
82. As a user, I want sessions in pi's JSONL format, so that my existing scripts and tools work on them.
83. As a pi user, I want to open a `ppi` session in pi, so that I can switch between them.
84. As a pi user, I want to import a pi session as a copy, so that I can continue it without risk to the original.
85. As a user, I want entries the agent does not understand preserved, so that no information is lost.
86. As a user, I want to continue my latest session or pick an earlier one, so that I can resume work.
87. As a user, I want to fork a session from an earlier message, so that I can try another approach.
88. As a user, I want to name a session, so that I can find it later.
89. As a user, I want a run without a saved session, so that throwaway questions leave nothing behind.
90. As a user, I want to see token usage and cost, so that I can control spending.

### Compaction

91. As a user, I want a long conversation compacted automatically before it exceeds the context window, so that I can keep working.
92. As a user, I want `/compact` with optional instructions, so that I control when it happens and what is kept.
93. As a user, I want the original entries kept in the file after compaction, so that the record stays complete.
94. As an extension author, I want to cancel or replace compaction, so that I can use my own strategy.

### Instructions, skills and prompt templates

95. As a user, I want `AGENTS.md` and `CLAUDE.md` read the way pi reads them, so that my existing instructions work.
96. As a user, I want skills in pi's format to work unchanged, so that I can share them between agents.
97. As a user, I want the model to see skill descriptions and load the full text only when needed, so that context is not wasted.
98. As a user, I want prompt templates to become slash commands with arguments, so that I can reuse prompts.

### Automation and auditing

99. As a script author, I want a JSON mode that writes events to stdout, so that another program can drive the agent.
100. As a user, I want to choose the thinking level, so that I can trade speed for depth.
101. As a user, I want to choose which tools are available for a run, so that I can restrict the agent.
102. As an extension author, I want to call a model through the configured providers, so that I can build my own compaction or sub-agents.
103. As an auditor, I want the session to show when an extension changed or blocked something, which extension it was, and what actually ran, so that the record is not misleading.
104. As an auditor, I want the user's answers to dialogs recorded, so that I can see who approved what.

## Implementation Decisions

### Reference and approach

- The behavioural reference is pi 1.11.0, for the features this spec names. A pi feature this spec does not mention is out of scope: ask before adding it.
- The code is written from scratch in Python. It is not a fork of an existing Python port, and extension hooks are part of the agent loop.
- We port concepts, not the runtime: TypeScript extensions do not run (ADR-0001).
- Python 3.12 or later, on macOS and Linux. The core runs on `asyncio`.
- V1 has two supported surfaces, the command-line interface and the SDK. The interface uses only the public SDK.

### Modules

- **Agent loop**: runs turns, executes tools, and handles queued messages, cancellation and event emission. It knows nothing of the terminal or of files on disk.
- **Provider layer**: one internal streaming interface with two implementations, Anthropic Messages and OpenAI-compatible chat completions. Authentication is by API key.
- **Extension host**: loads extensions, owns registrations, dispatches events and isolates errors.
- **Package manager**: records configured packages, drives `uv`, and discovers what packages provide.
- **Session store**: reads, appends to and forks sessions, and builds the model context from the entry tree.
- **Resources**: finds instructions, skills and prompt templates, and applies **Project Trust**.
- **Interface**: a basic interactive terminal UI, print mode and JSON mode. Options select the active tools, the thinking level and extra system prompt text.

### SDK

- Public surface: create, resume or run an unsaved session; prompt; subscribe; abort; close; read messages and the session path; typed errors.
- A prompt returns once the agent has settled. Prompting while busy is an error unless the caller chooses to steer or to queue a follow-up.
- Callers may pass extensions as functions, and a handler that answers dialogs. Without one, dialogs return "no answer".
- Discovery of extensions and Project Trust are off unless requested.
- The SDK installs no signal handlers and never replaces the host process.
- The agent loop, stores, resource loading and provider internals stay private.

### Extension contract

- An extension exposes one entry function named `extension`, sync or async, which receives the API object.
- Registration: tools, commands, flags, event handlers, providers.
- Actions: send a custom message, send a user message, append a custom entry, execute a subprocess, get and set active tools, read a flag, set the model, and use the shared event bus. Messages can be delivered as steering, as a follow-up, or with the next turn.
- The context passed to handlers offers: user interface, working directory, read-only session, current model, cancellation signal, abort and compact. As in pi, reload exists only on the context given to commands.
- A tool receives its arguments, the call ID, a cancellation signal, a progress callback and the context. It returns content, plus optional details and usage that are stored in the session. It may carry prompt guidance for the model, and may be registered at any time after loading.
- A tool can be declared sequential. As in pi, one sequential tool makes the whole batch of sibling calls run in order.
- On interruption, tools are signalled and given a short time to clean up and return. A tool that does not return is recorded as aborted, and any late result is ignored.
- Sync tools run in threads. Sync handlers run inline and must be quick. A thread cannot be killed, so a sync tool should check the signal.
- User interface methods: notify, select, confirm, input, set status. A flag reports whether a user is present. In print mode, dialogs return a "no answer" result and never block.
- Tool schemas are generated from type hints with Pydantic. A raw JSON Schema is accepted as an alternative.
- Event handlers may be sync or async.

- An extension can look up configured models and request a completion through the configured providers, including ones added by extensions.

### Events

V1 has exactly these 21 events, with pi's names and semantics:

- Session: `session_start`, `session_shutdown`, `session_before_compact`, `session_compact`
- Input and agent: `input`, `before_agent_start`, `agent_start`, `agent_end`, `agent_settled`, `turn_start`, `turn_end`
- Messages and context: `message_start`, `message_update`, `message_end`, `context`
- Tools: `tool_call`, `tool_result`, `tool_execution_start`, `tool_execution_update`, `tool_execution_end`
- Provider: `before_provider_request`

Semantics that must hold:

- Handlers run in extension load order: `-e` files, project, global, then packages. The first extension to register a tool name wins, and any extension wins over a built-in tool.
- `message_end` may replace the message before it is saved. `context` does not include system messages. Blocked or invalid calls skip `tool_result` but still emit `tool_execution_end`.
- `tool_call` input is mutable. Later handlers see earlier changes, and the changed input is validated again before the tool runs, and invalid input blocks the call. This is a deliberate departure from pi: a Python tool would otherwise receive values of the wrong type. A handler blocks by returning a block result with an optional reason.
- `tool_result` handlers chain, each returning a partial patch.
- Sibling tool calls are checked one at a time, then run concurrently. Their results are recorded in the order the model requested them.
- An error in a handler is reported and execution continues. The exception is `tool_call`, where an error blocks the tool.

### Audit entries

- The core appends `custom` entries of type `ppi.audit` to the session. Pi keeps them, leaves them out of the model's context, and does not display them.
- An entry is written when an extension changes tool input, blocks a call, patches a result, rewrites or handles user input, or changes the context, system prompt or provider request; when a run is aborted or a request retried; and when the user answers a dialog.
- Each entry names the extension and, where there is one, the tool call. For changed tool input it holds the input that actually ran.
- For a patched result or changed context it records only that a change happened, never the original, so that redaction is not undone.
- Sessions can contain secrets, as in pi. The documentation says so.

### Models

- A small built-in table gives the context window and prices of common models. Settings can add to it or override it.
- For an unknown model, cost is recorded as zero with a warning, and compaction happens only when the provider reports that the context is full.
- The thinking level can be chosen per run and is recorded in the session.
- Images are not supported. Image content in an imported session stays in the file, and the model receives a short text note in its place.

### Built-in tools

- Exactly four: `read`, `bash`, `edit`, `write`. An extension replaces one by registering a tool of the same name.

### Packages

- A package is a standard Python distribution. Extensions are declared as entry points in the `py_pi_agent.extensions` group. Skills and prompt templates are data files inside the distribution.
- All packages resolve together into one environment managed by the agent, using `uv` (ADR-0003). The agent's own dependencies take part in the resolution, so a package cannot break the agent.
- Every change resolves the full set of packages together, builds a new versioned environment, checks that it imports, and only then switches a pointer to it along with the configuration. Installing packages one at a time is not acceptable: it can break an earlier package without reporting an error. Running sessions keep the environment they started with.
- The `ppi` command is a small launcher that uses only the standard library. It lives in its own top-level module, because importing the SDK package would load the SDK's dependencies. It replaces itself with the managed environment's Python, in a mode that never imports modules from the current directory. Adding the environment to the import path is not acceptable: it mixes library versions and lets project code run before trust.
- When the launcher and the environment disagree on the agent version, the environment is resolved again.
- The command-line interface uses one global set of packages. A project carries local extensions instead.
- An application that uses the SDK installs packages as ordinary dependencies in its own environment, and opts in to discovering them. It never uses the managed environment.
- `uv` is a dependency of `py-pi-agent`, so one install command is enough.
- Package changes need a restart. `/reload` covers local extensions, skills, prompt templates and instructions.

### Reload

- Reload is refused during a run or compaction, and keeps flag values and active tools.
- Each local extension loads under its own module name, helper modules included, so two extensions can each have a `helper` module and reload leaves nothing stale.
- Reload emits `session_shutdown`, discards all registrations, loads extensions again and emits `session_start` with a reload reason. The conversation is preserved.

### Sessions

- The format is pi's JSONL v3 as written by pi 1.11.0 (ADR-0002). The session is the only execution record, and there is no separate trace file.
- The file is created at the first user message and is appended to after that.
- As in pi 1.11.0, system messages persist the prompt sections and tool declarations, and later changes are stored as patches.
- Entries in an existing file are never rewritten. A fork writes a new file that names its parent. Unknown entry types and unknown fields are preserved.
- Only one process may append to a session at a time.
- Context building honours compaction, `context_edit`, `custom_message`, `branch_summary` and shell execution messages, because imported pi sessions contain them.
- As in pi, a retry keeps the failed assistant entry and appends a `context_edit` that omits it from context.
- A compaction stores the full replayed prompt and tool declarations, and the first kept entry must be on the active path.
- For pi to open a file, the first line is the header with a string ID, the working directory exists, and every assistant message has complete usage including cost. New sessions begin with the model change, the thinking level change and the system message.
- Import migrates pi's older versions 1 and 2 in the copy.
- Import copies a pi session into our own directory. Nothing is ever written to pi's directory.
- Resume, fork, naming and unsaved runs are supported. The store supports the full entry tree even though v1 has no interface for browsing it.

### Configuration

- The distribution and main command are `py-pi-agent`, with `ppi` as the short command.
- Global configuration lives in `~/.ppi/` and project configuration in `.ppi/`.
- Skills load from the global directory, the project directory, packages, `~/.agents/skills`, and `.agents/skills` from the working directory up to the repository root. The project ones need Project Trust and the home one does not.
- Everything supplied by a project that can run code or steer the agent through configuration, skills or prompt templates needs Project Trust. Instruction files are read as pi reads them.

## Testing Decisions

A good test describes what a user or an extension author can observe. It never imports internal modules, so the internals can be reorganised without touching tests.

There are two seams, both public:

- **The SDK**, with a scripted fake HTTP server standing in for Anthropic and OpenAI-compatible endpoints. It covers the agent loop, extensions, sessions, compaction and audit entries.
- **The real `ppi` command, run as a process.** It covers the launcher, packages, Project Trust, print and JSON modes, exit codes and Ctrl-C. A few tests use a pseudo-terminal for the interactive interface.

Rules for both:

- **Observations**: SDK results and events, stdout, stderr, exit code, the session JSONL, files in the project, and the requests the fake server received.
- Tests use a temporary home and project, never touch the real `~/.ppi` or `~/.pi`, and need no network. They wait on signals from the fake server, never on sleeps.

What is covered:

- **Agent loop and tools**: scripted model responses that request tools, with parallel calls, failures and interruption.
- **Extensions**: real Python files loaded with `-e` or from the extension directories, covering every event and API method.
- **Packages**: prebuilt local fixture packages, including two with conflicting dependencies. A local wheel directory also holds the agent's dependencies, so installs work offline.
- **Sessions**: the JSONL written, plus resume, fork and import from fixture files in pi 1.11.0 format. Fixtures are generated once by the real pi 1.11.0 against the fake server in a temporary home, then committed. They are never copied from real sessions, which contain private data.
- **Compaction, retries and provider errors**: scripted by the fake server.

**One separate compatibility check** confirms that pi 1.11.0 opens a copy of a session written by `ppi` and completes one more turn. Everyday runs may skip it, but v1 is not accepted until it has passed.

Unit tests are the exception, reserved for pure logic that is hard to pin down from outside, such as text matching in `edit`.

There is no prior art in this repository, which has no code yet.

### Acceptance for v1

1. A sample package written for this project, containing an extension with a tool, a command and an event handler, plus a skill, a prompt template and a third-party dependency, installs with `ppi install`, works, and is gone after removal.
2. A permission gate in a single file blocks `rm -rf`.
3. A session written by `ppi` opens in pi 1.11.0 and continues for one more turn, and a pi 1.11.0 session can be imported and continued.
4. Installing two packages with conflicting dependencies gives a clear error, and the previous environment still works.

## Out of Scope

- Running existing TypeScript extensions
- Anything beyond a basic terminal UI: widgets, overlays, custom components, custom editors, themes, keyboard shortcuts and custom renderers
- Browsing the session tree (`/tree`) and summaries of abandoned branches
- MCP, code mode, virtual models and sub-agents, all of which can be built as packages
- OAuth and subscription login
- Image input
- The `session_before_fork` event
- RPC mode (JSON mode is one-way) and HTML export
- Span tracing and telemetry
- Packages configured per project
- Windows support
- Porting any existing pi package

## Further Notes

- The interface is a basic terminal UI: line editing with history, slash command completion, streamed output, tool call display, simple dialogs and a status line. Nothing beyond that is wanted.
- The reference copy of pi 1.11.0 is the official npm release: documentation, type declarations and compiled JavaScript. An older source checkout, 0.82.1, is useful for reading but differs in session format and API.
