# 18: Compaction

**What to build:** Long conversations are summarised before they exceed the context window, and the record stays complete.

**Blocked by:** 09 (Survive provider failures), 10 (Resume, fork, name and import sessions), 12 (The remaining events and actions)

**Status:** ready-for-agent

**Spec:** `../spec.md`, user stories 60, 91, 92, 93, 94

- [ ] Compaction runs automatically when the context window is known, and on the provider's overflow error when it is not
- [ ] `/compact` accepts instructions, and extensions can trigger, cancel or replace compaction
- [ ] Original entries stay in the file
- [ ] The entry has pi's fields, and pi 1.11.0 continues the session
- [ ] Interrupting or failing leaves the session usable
