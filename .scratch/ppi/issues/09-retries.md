# 09: Survive provider failures

**What to build:** Brief provider failures are retried, and lasting ones are explained.

**Blocked by:** 08 (OpenAI-compatible providers, model settings and cost)

**Status:** ready-for-agent

**Spec:** `../spec.md`, user stories 22, 23

- [ ] Rate limits, overload and dropped connections are retried with increasing delays
- [ ] As in pi, the failed assistant entry stays, and a `context_edit` keeps it out of the context
- [ ] Rejected requests and authentication errors are not retried, and give a clear message
- [ ] A retry wait can be interrupted
