# 17: Audit entries

**What to build:** Reading the session file alone shows what extensions changed and what the user approved.

**Blocked by:** 09 (Survive provider failures), 11 (Extension commands, flags and dialogs), 12 (The remaining events and actions)

**Status:** ready-for-agent

**Spec:** `../spec.md`, user stories 103, 104

- [ ] Every case listed in the spec writes a `ppi.audit` entry that names the extension and, where relevant, the tool call
- [ ] Changed tool input is recorded as it actually ran
- [ ] Patched results and changed context record that a change happened, without the original
- [ ] Audit entries never reach the model
- [ ] Pi 1.11.0 still opens such a session and completes a turn
