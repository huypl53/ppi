# 06: Extend the agent with one Python file

**What to build:** An author writes one file with an `extension` function, runs `ppi -e file.py`, and adds a tool or a permission gate. SDK callers can pass the function directly.

**Blocked by:** 03 (The agent uses tools: read and bash)

**Status:** ready-for-agent

**Spec:** `../spec.md`, user stories 14, 32, 33, 34, 35, 36, 37, 38, 39, 42, 43, 44, 45, 51, 58, 62, 63

- [ ] The entry function may be sync or async
- [ ] Tools can be typed functions or use a raw JSON Schema, and invalid arguments are rejected before the tool runs
- [ ] The full tool contract works: call ID, signal, progress, context, details, usage, prompt guidance, sequential mode, and registration after loading
- [ ] `tool_call` can block or change input, changed input is validated again, and an error in the handler blocks the call
- [ ] `tool_result` handlers chain in load order, and `tool_execution_*` events are emitted
- [ ] A tool with a built-in name replaces the built-in
- [ ] A failing extension is reported by name and the agent keeps running
- [ ] A one-file permission gate blocks `rm -rf`
