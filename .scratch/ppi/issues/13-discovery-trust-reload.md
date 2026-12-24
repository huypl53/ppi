# 13: Local extensions, Project Trust and reload

**What to build:** Extensions load automatically from the global and project directories, and the user approves a project first.

**Blocked by:** 11 (Extension commands, flags and dialogs), 12 (The remaining events and actions)

**Status:** ready-for-agent

**Spec:** `../spec.md`, user stories 64, 65, 66, 67, 68, 69

- [ ] Load order is `-e`, project, global, then packages
- [ ] Nothing gated in an untrusted project is loaded or run, including modules named like standard or third-party libraries
- [ ] The decision is remembered. Print mode never grants trust by itself, and an explicit option allows it
- [ ] Project settings load only after trust
- [ ] `/reload` picks up edits, including helper modules, and keeps the conversation, flags and active tools
- [ ] Two extensions can each have a helper module of the same name
