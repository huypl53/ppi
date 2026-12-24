# Pi Python Port

A lightweight Python port of the pi coding agent, built to be extended through Python extensions and packages.

## Language

**Pi**:
The original TypeScript coding agent that this project ports.
_Avoid_: Upstream, the original

**Extension**:
A code module that registers tools, commands and event handlers with the agent.
_Avoid_: Plugin, hook, addon

**Package**:
The unit of installation and sharing. It bundles **Extensions**, skills and prompt templates.
_Avoid_: Plugin, bundle

**Session**:
The persisted record of one conversation, holding **Entries** arranged as a tree. It is the only execution record the agent keeps.
_Avoid_: Trace, log, history, transcript

**Entry**:
One immutable record in a **Session**, linked to its parent **Entry**. A message is one kind of **Entry**.
_Avoid_: Event, line

**Project Trust**:
The user's approval for the agent to load **Extensions**, settings, skills and prompt templates supplied by a project directory.
_Avoid_: Permission, sandbox
