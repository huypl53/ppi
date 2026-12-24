# 01: First answer through the SDK and print mode

**What to build:** An application can create an unsaved session from Python, send a prompt, subscribe to streamed events and receive the final answer from an Anthropic model. `ppi -p` does the same from a shell, built on that SDK. This ticket also sets up the project and the scripted fake HTTP server that every later test uses.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

**Spec:** `../spec.md`, user stories 2, 3, 7, 8, 10, 11, 12, 16, 17, 21

- [ ] `ppi` and `py-pi-agent` run the same command
- [ ] Text reaches subscribers and stdout as it streams, not only at the end
- [ ] The API key comes from the environment. A missing key gives a clear message on stderr and a non-zero exit code
- [ ] The session closes cleanly, and closing twice is harmless
- [ ] The SDK discovers and trusts nothing by default, and installs no signal handlers
- [ ] Tests run through the public SDK and the real command, with no network
