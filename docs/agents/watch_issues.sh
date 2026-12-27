#!/bin/bash
# watch_issues.sh: end as soon as an issue is open that was not seen before, and print it.
set -u
state=${TMPDIR:-/tmp}/ppi-last-issue
issues() { gh issue list --state open --limit 50 --json number,title,author --jq "$1"; }
until [ -s "$state" ]; do issues '[.[].number] | max // 0' > "$state" || sleep 60; done
fails=0
while true; do
  if new=$(issues "[.[] | select(.number > $(cat "$state"))] | sort_by(.number)[] | \"#\(.number) [\(.author.login)] \(.title)\""); then
    fails=0
    if [ -n "$new" ]; then
      echo "$new"
      echo "$new" | tail -1 | sed 's/^#\([0-9]*\).*/\1/' > "$state"
      exit 0
    fi
  elif [ $((fails += 1)) -ge 15 ]; then
    echo "gh has failed 15 times in a row, so new issues are not seen." >&2
    exit 1
  fi
  sleep 60
done
