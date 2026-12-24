# 08: OpenAI-compatible providers, model settings and cost

**What to build:** Users can use any OpenAI-compatible endpoint, choose a model in settings or on the command line, and see what a session costs.

**Blocked by:** 02 (Conversations are recorded in pi's session format)

**Status:** ready-for-agent

**Spec:** `../spec.md`, user stories 18, 19, 20, 90

- [ ] Streaming and tool calls work against an OpenAI-compatible endpoint with a custom base URL
- [ ] A small built-in table holds context windows and prices, and settings can add to it or override it
- [ ] An unknown model records zero cost and shows a warning
- [ ] The model can be switched during a session, and the switch is recorded
- [ ] Token usage and cost can be shown for a session
