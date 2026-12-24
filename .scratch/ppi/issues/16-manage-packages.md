# 16: Manage packages safely

**What to build:** Users can install from PyPI or git, and list, update and remove packages, without breaking what already works.

**Blocked by:** 14 (Instructions, skills and prompt templates), 15 (Install a package from a local path)

**Status:** ready-for-agent

**Spec:** `../spec.md`, user stories 70, 71, 73, 74, 76, 79

- [ ] Every change resolves all packages together, and switches over only after the new environment has been built and checked
- [ ] A conflict fails, names the packages involved, and leaves the old environment and configuration in use
- [ ] Running sessions are unaffected, and the user is told to restart
- [ ] A package can also provide skills and prompt templates
- [ ] If upgrading the agent conflicts with an installed package, the message says so and the user can still remove that package
- [ ] SDK applications can opt in to discovering packages in their own environment
