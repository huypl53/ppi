# 05: Interrupt a run cleanly

**What to build:** A running prompt can be cancelled from the SDK, or with Ctrl-C in print mode, and the session can be continued afterwards.

**Blocked by:** 03 (The agent uses tools: read and bash)

**Status:** ready-for-agent

**Spec:** `../spec.md`, user stories 6, 13

- [ ] Tools get a cancellation signal and a short time to clean up and return a result
- [ ] Tools that do not return are recorded as aborted, and late results are ignored
- [ ] Every recorded tool call has a result after an interruption
- [ ] A second Ctrl-C exits immediately
- [ ] No child process is left running
