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
- Before you finish, make this pass: `uv run ruff check && uv run ruff format --check && uv run ty check && uv run pytest`

## Agent skills

### Issue tracker

Specs and tickets are GitHub issues. A ticket's parent issue is its spec: read both before building a feature. When creating or updating one, see `docs/agents/issue-tracker.md`.

### Triage labels

When setting a ticket's status, see `docs/agents/triage-labels.md`.

### Domain docs

Before naming a concept or changing a design, read `GLOSSARY.md` and the relevant ADRs. See `docs/agents/domain.md`.

## Reference material

When you need pi's exact behaviour, read `pi-1.11.0-npm` (docs, type declarations, compiled JavaScript) in the `pi-dev` directory beside the main checkout. `pi-agent` there is older TypeScript: easier to read, but 1.11.0 wins where they differ. Both are read-only. This finds `pi-dev` from any worktree:

`echo "$(git rev-parse --path-format=absolute --git-common-dir)/../../pi-dev"`
