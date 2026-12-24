# 04: The agent changes files: edit and write

**What to build:** The model can create files and make exact text replacements.

**Blocked by:** 03 (The agent uses tools: read and bash)

**Status:** ready-for-agent

**Spec:** `../spec.md`, user stories 27, 28, 30, 31

- [ ] An edit whose text is missing or matches more than once leaves the file unchanged and tells the model why
- [ ] Concurrent changes to one file are applied one after another
- [ ] Line endings and encoding of edited files are preserved
- [ ] Text matching has focused unit tests
