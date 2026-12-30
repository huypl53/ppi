#!/bin/bash
# worker.sh <issue> <model> [file with a message]: run or continue the worker of a round, in a sandbox.
# It can write only to its worktree, git, its own home, the cache of uv and temporary directories.
set -euo pipefail
n=$1 model=$2 message=${3:-}
main=$(cd "$(dirname "$0")/../.." && pwd -P)
tree=$(cd "$main/../ppi-round-$n" && pwd -P)
home=$main/../ppi-homes/$n
mkdir -p "$home/.ppi" "$home/tmux"
home=$(cd "$home" && pwd -P)
cache=$(uv cache dir)
# Workers use what the rounds have built, so that its defects show up.
cat > "$home/.ppi/settings.json" <<JSON
{"extensions": ["builtin:loop_guard", "builtin:background", "builtin:todo", "builtin:fallback", "builtin:check"],
 "checkCommands": {"*.py": "uv run ruff check --quiet --output-format concise --select E9,F63,F7,F82 \\"\$FILE\\""},
 "fallbackModels": ["proxy/$model", "proxy/glm-5.4"],
 "providers": {"proxy": {"baseUrl": "http://localhost:8317/v1", "apiKey": "\$CLIPROXY_API_KEY",
  "models": [{"id": "claude-fable-5", "contextWindow": 200000}]}}}
JSON
# The worker has no access to GitHub.
for i in 1 "$n"; do
  gh issue view "$i" --json title,body,comments \
    --jq '"# \(.title)\n\n\(.body)", (.comments[] | "\n## Comment\n\n\(.body)")' > "$home/issue-$i.md"
done
profile='(version 1)
(allow default)
(deny file-write* (subpath "/Users"))
(allow file-write* (subpath (param "TREE")) (subpath (param "GIT")) (subpath (param "HOME")) (subpath (param "CACHE")))
(deny file-write* (subpath (string-append (param "GIT") "/hooks")) (literal (string-append (param "GIT") "/config")))
; `pkill -f ppi` once killed the worker of another round, three times.
(deny signal)
(allow signal (target same-sandbox))
; A tmux server that already runs would start commands outside of the sandbox.
(deny file* (subpath (param "TMUX")))
(deny network-outbound (subpath (param "TMUX")))'
rules=$(cat "$main/docs/agents/self-improvement.md")
if [ -n "$message" ]; then text=$(cat "$message"); else text="Do the round for issue #$n."; fi
text="$text

The issue is in $home/issue-$n.md, and its parent in $home/issue-1.md."
out=$(mktemp)
cd "$tree"
for _ in 1 2 3; do
  # The largest session, because the worker's own tests may leave newer ones.
  session=$(find "$home/.ppi/sessions" -path "*ppi-round-$n--/*.jsonl" -exec ls -S {} + 2>/dev/null | head -1 || true)
  env -u TMUX BROWSER="/nonexistent %s &" HOME="$home" TMUX_TMPDIR="$home/tmux" UV_CACHE_DIR="$cache" GIT_CONFIG_GLOBAL="$HOME/.gitconfig" \
    sandbox-exec -D TREE="$tree" -D GIT="$main/.git" -D HOME="$home" -D CACHE="$cache" -D TMUX="/private/tmp/tmux-$(id -u)" -p "$profile" \
    ppi -p ${session:+--session "$session"} --model "proxy/$model" --thinking low \
    --append-system-prompt "$rules" "$text" < /dev/null | tee "$out" || true
  if grep -q "RESULT:" "$out"; then exit 0; fi
  text="Your last answer arrived empty or cut off, and there is no report yet. Look at git status and git log for what is done, and go on in small steps. End with the report."
done
echo "The worker stopped three times without a report." >&2
exit 1
