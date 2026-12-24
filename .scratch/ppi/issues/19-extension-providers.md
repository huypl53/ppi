# 19: Providers and model calls from extensions

**What to build:** Extensions can add a provider, and call models themselves.

**Blocked by:** 08 (OpenAI-compatible providers, model settings and cost), 12 (The remaining events and actions)

**Status:** ready-for-agent

**Spec:** `../spec.md`, user stories 24, 102

- [ ] A registered provider can be selected like a built-in one, with its own models, prices and authentication
- [ ] An extension can stream a reply for a protocol the core does not know
- [ ] An extension can look up models, request a completion and set the current model
- [ ] An extension's own model use can be reported in the session usage
