You are working on `ppi`, a small terminal coding agent in Python. It ports the concepts of the pi coding agent and is extended through Python extensions and packages.

@AGENTS.local.md

## Guidelines

- Keep the core small. Prefer solving a need with an extension or package over adding to the core.
- Pi 1.11.0 defines the behaviour of the features the spec names. Ask before adding a pi feature it does not name.
- The command-line interface uses only the public SDK, as any other application would.
- Test through the public SDK or the real `ppi` command, so internals can change freely. Unit tests are for pure logic that is hard to reach from outside.
- Run tests in a temporary home and project, without network. Never touch the real `~/.ppi` or `~/.pi`.
- After changing what `ppi` does, also run the real `ppi` in a temporary home and read the session JSONL it wrote: does it show what really happened, in order? Drive the terminal UI in `tmux` (`send-keys`, `capture-pane -p`) and look at the screen. Report what you saw.
- Type everything in `src/`, and avoid `Any`. Comment only on why.
- An error message names the actual cause and how to fix it.
- Give a reason in the commit message when adding a dependency.
- When a term or decision changes, update `GLOSSARY.md` or `docs/adr/` in the same change.
- Before you finish, make this pass: `uv run ruff check && uv run ruff format --check && uv run ty check`, and `uv run pytest` with the test files that your change can affect. CI runs the whole suite, which takes minutes: after a push, wait for it and fix what fails.

## Agent skills

### Issue tracker

Specs and tickets are GitHub issues. A ticket's parent issue is its spec: read both before building a feature. When creating or updating one, see `docs/agents/issue-tracker.md`.

### Triage labels

When setting a ticket's status, see `docs/agents/triage-labels.md`.

### Domain docs

Before naming a concept or changing a design, read `GLOSSARY.md` and the relevant ADRs. See `docs/agents/domain.md`.

### Self-improvement

Before starting or verifying a round in which `ppi` works on its own source, read `docs/agents/run-a-round.md`.

## Reference material

When you need pi's exact behaviour, read `pi-1.11.0-npm` (docs, type declarations, compiled JavaScript) in the `pi-dev` directory beside the main checkout. `pi-agent` there is older TypeScript: easier to read, but 1.11.0 wins where they differ. Both are read-only. This finds `pi-dev` from any worktree:

`echo "$(git rev-parse --path-format=absolute --git-common-dir)/../../pi-dev"`

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- When graphify-out/graph.json exists, use the graph before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. For a precise structural lookup, run a terse `file:line` command — `graphify def NAME`, `graphify callers NAME` / `graphify callees NAME` (add `--depth 3` for callers of callers), `graphify chain FROM TO`, `graphify importers FILE`, `graphify tests NAME`, or `graphify outline FILE`; `callers` already cross-checks with rg, so do not grep again to confirm. Use `graphify query "<question>"` for a broad question about how a feature spans files. Read raw files only for the lines these commands point to. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. When the answer is under a Markdown heading, `graphify section "<heading>"` prints that section's text, so the .md need not be opened. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.

