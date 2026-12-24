# 11: Extension commands, flags and dialogs

**What to build:** Extensions can add slash commands and command-line flags, and ask the user questions.

**Blocked by:** 06 (Extend the agent with one Python file), 07 (Basic terminal interface)

**Status:** ready-for-agent

**Spec:** `../spec.md`, user stories 15, 40, 41, 55, 56

- [ ] Notify, select, confirm, input and set status work in the terminal
- [ ] Dialogs from concurrent tools are shown one at a time, and streamed output pauses while one is open
- [ ] Interrupting a dialog does not swallow the next line typed
- [ ] In print mode, and in the SDK without a handler, dialogs return "no answer" and never block
- [ ] An SDK caller can answer dialogs from its own code
- [ ] Extensions can tell whether a user is present
