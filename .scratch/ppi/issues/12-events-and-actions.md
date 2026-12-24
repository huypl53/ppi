# 12: The remaining events and actions

**What to build:** Extensions can observe and steer the whole run.

**Blocked by:** 05 (Interrupt a run cleanly), 06 (Extend the agent with one Python file)

**Status:** ready-for-agent

**Spec:** `../spec.md`, user stories 46, 47, 48, 49, 50, 52, 53, 54, 57, 59, 61

- [ ] The session start and shutdown, input, agent, turn, message, context and provider request events behave as the spec says
- [ ] Changes made in `context` affect only the request, not the session
- [ ] `message_end` can replace a message before it is saved
- [ ] Send message, send user message, append entry, exec, get and set active tools, and the event bus work
- [ ] Messages can be delivered as steering, as a follow-up or with the next turn
- [ ] `session_shutdown` also runs on Ctrl-C and on termination
- [ ] A handler can abort the run
