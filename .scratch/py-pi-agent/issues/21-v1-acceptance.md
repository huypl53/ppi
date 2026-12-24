# 21: Sample package, guides and v1 acceptance

**What to build:** A new user can install `ppi`, write an extension, ship a package and embed the SDK by following the documentation, and every v1 acceptance criterion passes.

**Blocked by:** 04 (The agent changes files: edit and write), 16 (Manage packages safely), 17 (Audit entries), 18 (Compaction), 19 (Providers and model calls from extensions), 20 (JSON mode, tool selection and thinking level)

**Status:** ready-for-agent

**Spec:** `../spec.md`, the acceptance criteria for v1

- [ ] The sample package has a tool, a command, an event handler, a skill, a prompt template and a third-party dependency. It installs, works and is removed cleanly
- [ ] The other acceptance criteria in the spec pass, including the check with the real pi 1.11.0, which is not skipped
- [ ] Short guides cover first use, extensions, packages and the SDK, and their examples run as tests
- [ ] The documentation says that packages run with full system access and that sessions can contain secrets
