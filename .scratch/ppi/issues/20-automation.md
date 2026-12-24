# 20: JSON mode, tool selection and thinking level

**What to build:** Other programs can drive `ppi`, which is enough to build sub-agents as a package.

**Blocked by:** 06 (Extend the agent with one Python file), 08 (OpenAI-compatible providers, model settings and cost)

**Status:** ready-for-agent

**Spec:** `../spec.md`, user stories 99, 100, 101

- [ ] JSON mode writes one event per line to stdout, and diagnostics only to stderr
- [ ] Options choose the active tools, the thinking level and extra system prompt text
- [ ] The thinking level is sent to both provider types and recorded in the session
- [ ] Thinking content survives a round trip where the provider requires it
