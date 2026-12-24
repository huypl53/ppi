## Agent skills

### Issue tracker

Issues and specs live as local markdown files under `.scratch/<feature>/`. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.

## Reference material

Pi 1.11.0, the behavioural reference, is at `../pi-dev/pi-1.11.0-npm` (docs, type declarations and compiled JavaScript from the npm release). An older TypeScript checkout, 0.82.1, is at `../pi-dev/pi-agent`: easier to read, but 1.11.0 wins where they differ. Both are read-only and outside this repository.
