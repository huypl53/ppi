# 07: Basic terminal interface

**What to build:** `ppi` with no prompt opens an interactive conversation in the terminal.

**Blocked by:** 05 (Interrupt a run cleanly)

**Status:** ready-for-agent

**Spec:** `../spec.md`, user stories 4, 5, 9

- [ ] Line editing with history, and completion of slash commands
- [ ] Streamed answers, tool calls with their outcome, and one status line
- [ ] Ctrl-C interrupts the run without leaving the program
- [ ] A message typed during a run is queued as steering or as a follow-up
- [ ] A help command lists the commands available
- [ ] Pseudo-terminal tests cover typing, interrupting and leaving
