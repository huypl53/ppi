# Run and verify a round of self-improvement

For the **verifier**, who starts the worker and checks its result. The worker gets [`self-improvement.md`](self-improvement.md).

## Start

Take an issue that is `ready-for-agent` and has an _Acceptance_ section: command, evidence, counter-case. Then, from the main checkout, in a shell that has the key of the provider:

```sh
n=27
git worktree add -b "round-$n" "../ppi-round-$n"
rules=$(cat docs/agents/self-improvement.md)
cd "../ppi-round-$n" && ppi -p --name "round-$n" --model proxy/claude-fable-5 --thinking low \
  --append-system-prompt "$rules" "Do the round for issue #$n." < /dev/null
```

The local proxy cuts an answer off after about three minutes and still calls it complete. More thinking than `low` runs into that on a large issue.

`ppi` is the installed version, so the worker cannot break itself while it edits. The rules come from the main checkout, so it cannot edit them either.

In Claude Code, run this as a background command (`run_in_background`): its end wakes the session, which then verifies. Without a `RESULT` in its output the worker did not finish, whatever the exit status is, so read the end of its session before you start again. `ppi` is no sandbox: the worker has the rights of the user and can read the key.

## Verify

The report says where to look. It proves nothing.

1. **Boundaries**: `git diff --stat v1...round-$n`. Reject the round if it touches existing tests, CI, `AGENTS.md` or `docs/agents/`, and check that nothing was pushed.
2. **Red**: run the scenario of the issue, not of the report, on `v1`. It must fail.
3. **Green and counter-case**: run both on the branch with the real `ppi` in a temporary home, and with a real model. Read the session JSONL, the files and the exit status. Use `tmux` if the change can be seen on the screen.
4. **Diff**: read all of it, for what the scenario does not reach.
5. **Findings**: reproduce each one in a temporary home. File those that reproduce as [issues](issue-tracker.md) with `bug` and `needs-triage`, after a search for duplicates. The repository is public, so leave out keys, private paths and conversations. Make one `ready-for-agent` once its behaviour is decided and it has an _Acceptance_ section.

If it fails, start the worker again with `--continue`, the same `--append-system-prompt` and what you saw, twice at most. Then split the issue, or change the model.

## Close the loop

The user has left the loop to the verifier. If every step holds: merge into `v1`, push it, wait for CI, `uv tool install --reinstall .`, and remove the worktree. Turn on a new extension in the next rounds: its defects then show up as findings.

Tell the user the verdict of each round with its evidence, and go on with the next issue. Ask only about what the loop may not decide: `master`, a release, a change of the spec that no issue asks for, and whatever cannot be undone. After five rounds, or if no issue is `ready-for-agent`, look at the direction with the user.
