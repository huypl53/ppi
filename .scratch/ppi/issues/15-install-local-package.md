# 15: Install a package from a local path

**What to build:** `ppi install ./my-package` makes a package's extensions available on the next start. This ticket introduces the launcher and the managed environment.

**Blocked by:** 06 (Extend the agent with one Python file)

**Status:** ready-for-agent

**Spec:** `../spec.md`, user stories 72, 75, 77, 78

- [ ] The launcher uses only the standard library, and replaces itself with the managed environment's Python without importing anything from the current directory
- [ ] It works when the installing Python differs from the managed one
- [ ] The managed environment contains the agent itself, including when it runs from a development checkout
- [ ] The package's dependencies are installed, and the project's own virtual environment is untouched
- [ ] Extensions are found through entry points
- [ ] Code edits in a local package apply after a restart
- [ ] Tests install offline from prebuilt wheels
