# 03: The agent uses tools: read and bash

**What to build:** The model can read files and run shell commands, and keeps going until it is finished. Calls and results are recorded in the session.

**Blocked by:** 02 (Conversations are recorded in pi's session format)

**Status:** ready-for-agent

**Spec:** `../spec.md`, user stories 1, 25, 26, 29

- [ ] Several calls in one reply are checked in order and run concurrently, and results are recorded in the order requested
- [ ] Shell commands have a timeout, and their whole process group ends with them
- [ ] Long output is truncated with a notice
- [ ] Invalid arguments and tool failures go back to the model as error results
- [ ] A reply cut off by the length limit does not run its tool calls
