"""How a worker used its tools: `python3 docs/agents/tool_use.py <session.jsonl>...`"""

import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

CAUSES = {
    "provider joined calls (#38)": r"Extra data: line",
    "provider cut the call (#39)": r"Unterminated string starting|call arrived incomplete",
    "wrong syntax for sed, grep or the shell": r"sed: |(grep|rg): (?!.*No such file)"
    r"|regex parse error|unexpected EOF|syntax error",
    "command not found": r"command not found|failed to run command",
    "path does not exist": r"No such file or directory",
    "one-off Python failed": r"Traceback \(most recent|SyntaxError",
    "edit did not match": r"Could not find|No changes made|overlap in",
    "timed out": r"Command timed out",
}
SAID_NO = re.compile(
    r"AssertionError|\b[1-9]\d* fail(ed)?\b|Found \d+ errors?\.|would be reformatted"
    r"|^\(no output\)\s+Command exited with code 1$"
)
"""A command that ran well and whose answer is no: a red test, a linter, a grep that found
nothing. That is what it is for, and no wrong use of a tool."""
SLOW = 120
READS = re.compile(r"\s*(cd \S+ && )?(cat|head|tail|sed -n) [^|;&<>]*$")


def main(path: Path) -> None:
    calls: dict[str, tuple[int, str, str, str]] = {}
    names: Counter[str] = Counter()
    failed: Counter[str] = Counter()
    hidden: Counter[str] = Counter()
    lines: list[str] = []
    reads = said_no = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        message = entry.get("message") or {}
        if message.get("role") == "assistant":
            for block in message["content"]:
                if block["type"] == "toolCall":
                    shown = json.dumps(block["arguments"], ensure_ascii=False)
                    names[block["name"]] += 1
                    place = names.total()
                    calls[block["id"]] = (
                        place,
                        block["name"],
                        shown,
                        entry["timestamp"],
                    )
                    reads += bool(READS.match(block["arguments"].get("command") or "|"))
        elif message.get("role") == "toolResult" and message["toolCallId"] in calls:
            number, name, shown, start = calls[message["toolCallId"]]
            text = " ".join(part.get("text", "") for part in message["content"])
            took = datetime.fromisoformat(entry["timestamp"])
            seconds = (took - datetime.fromisoformat(start)).total_seconds()
            # The end holds the error, and the middle may quote a file that has such words.
            found = (c for c, words in CAUSES.items() if re.search(words, text[-600:]))
            cause = next(found, None)
            if (
                message.get("isError")
                and name == "bash"
                and SAID_NO.search(text[-600:])
            ):
                said_no += 1
                if seconds < SLOW:
                    continue
                cause = "the answer was no"
            elif message.get("isError"):
                cause = cause or "other"
                failed[cause] += 1
            elif cause and name == "bash":
                hidden[cause] += 1
                cause += ", but exit 0"
            elif seconds < SLOW:
                continue
            slow = f" {seconds:.0f} s" if seconds >= SLOW else ""
            lines.append(
                f"  #{number} {name}{slow} [{cause or 'slow'}] {shown[:160]}\n"
                f"      {text.strip()[-140:]!r}"
            )
    print(f"{path.name}: {names.total()} calls {dict(names)}")
    print(f"  failed: {failed.total()} {dict(failed)}")
    print(f"  not counted, because the answer was no: {said_no}")
    print(f"  failed with exit 0, by their words: {hidden.total()} {dict(hidden)}")
    print(f"  bash calls that only read a file: {reads}")
    print("\n".join(lines))


for name in sys.argv[1:]:
    main(Path(name))
