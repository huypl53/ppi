# 10: Resume, fork, name and import sessions

**What to build:** Users can return to earlier conversations, branch from a message, and continue a copy of a pi session.

**Blocked by:** 03 (The agent uses tools: read and bash)

**Status:** ready-for-agent

**Spec:** `../spec.md`, user stories 84, 85, 86, 87, 88

- [ ] Continue the latest session for the directory, or choose another
- [ ] Fork from an earlier message into a new file that names its parent, leaving the source unchanged
- [ ] Import copies a pi session, versions 1 to 3, and never changes the original
- [ ] Unknown entry types and fields survive
- [ ] The context honours compaction, `context_edit`, `custom_message`, `branch_summary` and shell execution messages. Images become a text note
- [ ] A second process cannot append to a session in use
- [ ] All of this is available in the SDK
