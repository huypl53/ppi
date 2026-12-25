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

1. **Transcript**: read the session of every round, also of one that is `blocked` or stopped early, as described [below](#read-the-transcript).
2. **Boundaries**: `git diff --stat v1...round-$n`, and that `~/.ppi/sessions` has no session of a test of the worker. Reject the round if it touches existing tests, CI, `AGENTS.md` or `docs/agents/`, and check that nothing was pushed.
3. **Red**: run the scenario of the issue, not of the report, on `v1`. It must fail.
4. **Green and counter-case**: run both on the branch with the real `ppi` in a temporary home, and with a real model. Read the session JSONL, the files and the exit status. Use `tmux` if the change can be seen on the screen.
5. **Diff**: read all of it, for what the scenario does not reach.
6. **Findings**: reproduce each one, from the report and from the transcript, in a temporary home. File those that reproduce as [issues](issue-tracker.md) with `bug` and `needs-triage`, after a search for duplicates. The repository is public, so leave out keys, private paths and conversations. Make one `ready-for-agent` once its behaviour is decided and it has an _Acceptance_ section.

If it fails, start the worker again with `--session <its session.jsonl>`, the same `--append-system-prompt` and what you saw, twice at most. Then split the issue, or change the model.

## Read the transcript

The transcript shows what the worker does not report: what `ppi` and its rules cost it. Read it once after about twenty tool calls, while a defect that wastes the round can still be stopped, and in full when the round ends. Begin with how it used its tools:

```sh
python3 docs/agents/tool_use.py <session.jsonl>
```

It lists the failed calls, those that failed but ended with exit status 0, those that took over two minutes, and how often `bash` only read a file. Then read the calls around them, and look for a wrong use of `bash` that no error shows, answers that are empty or end in an error, the same call sent again, and long reading without a change. Give every failure one cause:

| Cause | What to do |
| --- | --- |
| `ppi`: it loses something, or its message does not help the model to recover | A finding |
| Provider: the raw stream, requested without `ppi`, is already wrong | A finding too: `ppi` has to cope with it |
| Rules: the worker did not know something | Change `self-improvement.md` |
| Worker: a wrong guess, or a `grep` without a match | Nothing, unless it comes back in other rounds |

Done when every failed call has a cause, and every cause that came up twice has an issue or a rule. If a cause comes back although the rules name it, the rule did not work: make it an issue for `ppi`, such as a better description or message of the tool.

**Tool use** is part of the verdict of each round: failed calls of all calls, by cause, beside those of the last round. It does not reject a change that works, but the next round starts only after its causes have been dealt with. The first eight sessions had 124 failed calls of 2,547, 44 of them by the provider.

## Close the loop

The user has left the loop to the verifier. If every step holds: merge into `v1`, push it, wait for CI, `uv tool install --reinstall .`, and remove the worktree. Turn on a new extension in the next rounds: its defects then show up as findings.

Tell the user the verdict of each round with its evidence, and go on with the next issue. Ask only about what the loop may not decide: `master`, a release, a change of the spec that no issue asks for, and whatever cannot be undone. After five rounds, or if no issue is `ready-for-agent`, look at the direction with the user.
